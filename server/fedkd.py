"""FR3 + FR4 — Central aggregation server.

FedKD : z̄ = Σ_k (n_k / n) · z_k            (sample-weighted logit average)
FedLC : z̃_c = z̄_c − τ·log p_c            (≡ multiplying class probs by (1/p_c)^τ;
                                          p = class prior, so minority classes are
                                          not drowned out by No-DR)
KD    : L = T² · KL(softmax(z̃/T) ‖ softmax(f_g(x)/T))  on the public batch

The server only ever sees LogitUpdate messages (no weights, no gradients, no
private images). Its global model is trained purely on public images + those
logits, so it inherits the nodes' DP guarantee by post-processing.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common.model import all_trainable, build_model, train_mode, trainable_params
from common.utils import autocast, make_scaler
from orchestrator.messages import GlobalModelUpdate, LogitUpdate


class FedKDLoss(nn.Module):
    def __init__(self, temperature: float = 3.0):
        super().__init__()
        self.T = temperature

    def forward(self, student_logits, teacher_logits, weights=None):
        T = self.T
        kl = F.kl_div(F.log_softmax(student_logits / T, 1),
                      F.softmax(teacher_logits / T, 1), reduction="none").sum(1)
        if weights is not None:
            kl = kl * weights
        return kl.mean() * T * T


def balance_weights(targets: torch.Tensor, prior: torch.Tensor, beta: float) -> torch.Tensor:
    """Class-balanced distillation: public image i gets weight sum_c p_i(c)/prior_c^beta
    (p_i = teacher probs), normalised to mean 1. Rare grades (Severe, Mild) pull harder on
    the student. Public data only -> no privacy cost."""
    p = F.softmax(targets.float(), 1)
    w = (p * prior.to(p).pow(-beta)).sum(1)
    return w / w.mean()


def fedkd_aggregate(updates: list[LogitUpdate], space: str = "logits", weighting: str = "samples",
                    temperature: float = 1.0) -> torch.Tensor:
    """Combine node outputs on the public batch into one teacher (returned as logits).

    space="logits", weighting="samples": z̄ = Σ (n_k/n) z_k          (report FR3 formula)
    space="probs"                       : average softmax(z_k/T), return T·log(p̄)
                                          (FedDF-style ensemble; one node can't veto a class
                                          with a huge negative logit)
    weighting="class_counts"            : node k's vote on class c is weighted by n_kc, its
                                          number of training images of class c (needs counts)
    """
    C = updates[0].logits.shape[1]
    if weighting == "class_counts" and all(u.class_counts for u in updates):
        cnt = torch.tensor([u.class_counts for u in updates], dtype=torch.float32) + 1e-3  # [K,C]
        w = (cnt / cnt.sum(0, keepdim=True))[:, None, :]                                  # [K,1,C]
    else:
        n = sum(u.sample_count for u in updates)
        w = torch.tensor([u.sample_count / n for u in updates]).view(-1, 1, 1).expand(-1, 1, C)
    Z = torch.stack([u.logits.float() for u in updates])                                  # [K,P,C]
    if space == "probs":
        p = (w * F.softmax(Z / temperature, -1)).sum(0)
        p = p / p.sum(1, keepdim=True)
        return temperature * torch.log(p.clamp_min(1e-8))
    return (w * Z).sum(0)


def class_prior(updates: list[LogitUpdate], z_bar: torch.Tensor, source: str, num_classes: int):
    if source == "class_counts" and all(u.class_counts for u in updates):
        cnt = np.sum([u.class_counts for u in updates], axis=0).astype(np.float64)
        p = torch.tensor(cnt / cnt.sum(), dtype=torch.float32)
    else:  # estimated from the aggregated predictions themselves (no extra info sent)
        p = F.softmax(z_bar, 1).mean(0)
    return p.clamp_min(1e-4)


def fedlc_calibrate(z_bar: torch.Tensor, prior: torch.Tensor, tau: float) -> torch.Tensor:
    return z_bar - tau * torch.log(prior).to(z_bar)


class FedKDServer:
    def __init__(self, cfg, public_ds, device):
        self.cfg, self.device = cfg, device
        self.model = build_model(cfg).to(device)
        self.public_ds = public_ds
        self.kd_loss = FedKDLoss(cfg.fedkd.temperature)
        self.round = 0
        self.last = {}
        self.sample_w = None

    def broadcast(self, epsilon_spent: float = 0.0) -> GlobalModelUpdate:
        sd = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        return GlobalModelUpdate(self.round, sd, epsilon_spent)

    def aggregate(self, updates: list[LogitUpdate]) -> torch.Tensor:
        fk = self.cfg.fedkd
        z_bar = fedkd_aggregate(updates, fk.get("aggregate_space", "logits"),
                                fk.get("node_weighting", "samples"), fk.temperature)
        info = {"prior": None}
        if self.cfg.fedlc.enabled:
            prior = class_prior(updates, z_bar, self.cfg.fedlc.prior_source,
                                self.cfg.data.num_classes)
            z = fedlc_calibrate(z_bar, prior, self.cfg.fedlc.tau)
            info["prior"] = prior.tolist()
        else:
            z = z_bar
        self.sample_w = None
        beta = fk.get("balance_beta", 0.0)
        if beta:
            prior_b = class_prior(updates, z_bar, "class_counts", self.cfg.data.num_classes)
            self.sample_w = balance_weights(z, prior_b, beta)
        info["teacher_class_dist"] = np.bincount(
            z.argmax(1).numpy(), minlength=self.cfg.data.num_classes).tolist()
        self.last = info
        return z

    def distill(self, targets: torch.Tensor) -> float:
        # the server only ever sees public images -> may train the whole network
        with all_trainable(self.model, self.cfg.fedkd.get("public_trains_all", False)):
            return self._distill(targets)

    def _distill(self, targets: torch.Tensor) -> float:
        cfg = self.cfg.fedkd
        train_mode(self.model)
        opt = torch.optim.AdamW(trainable_params(self.model), lr=cfg.distill_lr,
                                weight_decay=self.cfg.train.weight_decay)
        amp = self.cfg.train.get("amp", False)
        scaler = make_scaler(self.device, amp)
        loader = DataLoader(self.public_ds, batch_size=cfg.distill_batch_size, shuffle=True,
                            num_workers=self.cfg.data.num_workers,
                            pin_memory=self.device.type == "cuda")
        targets = targets.to(self.device)
        sw = self.sample_w.to(self.device) if self.sample_w is not None else None
        losses = []
        for _ in range(cfg.distill_epochs):
            for x, idx in loader:
                x = x.to(self.device, non_blocking=True)
                with autocast(self.device, amp):
                    out = self.model(x)
                i = idx.to(self.device)
                loss = self.kd_loss(out.float(), targets[i], None if sw is None else sw[i])
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                losses.append(loss.item())
        self.round += 1
        return float(np.mean(losses))

    def step(self, updates: list[LogitUpdate]) -> float:
        return self.distill(self.aggregate(updates))
