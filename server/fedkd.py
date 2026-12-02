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

from common.model import build_model, train_mode, trainable_params
from common.utils import autocast, make_scaler
from orchestrator.messages import GlobalModelUpdate, LogitUpdate


class FedKDLoss(nn.Module):
    def __init__(self, temperature: float = 3.0):
        super().__init__()
        self.T = temperature

    def forward(self, student_logits, teacher_logits):
        T = self.T
        return F.kl_div(F.log_softmax(student_logits / T, 1),
                        F.softmax(teacher_logits / T, 1), reduction="batchmean") * T * T


def fedkd_aggregate(updates: list[LogitUpdate]) -> torch.Tensor:
    n = sum(u.sample_count for u in updates)
    return sum((u.sample_count / n) * u.logits.float() for u in updates)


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

    def broadcast(self, epsilon_spent: float = 0.0) -> GlobalModelUpdate:
        sd = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        return GlobalModelUpdate(self.round, sd, epsilon_spent)

    def aggregate(self, updates: list[LogitUpdate]) -> torch.Tensor:
        z_bar = fedkd_aggregate(updates)
        info = {"prior": None}
        if self.cfg.fedlc.enabled:
            prior = class_prior(updates, z_bar, self.cfg.fedlc.prior_source,
                                self.cfg.data.num_classes)
            z = fedlc_calibrate(z_bar, prior, self.cfg.fedlc.tau)
            info["prior"] = prior.tolist()
        else:
            z = z_bar
        info["teacher_class_dist"] = np.bincount(
            z.argmax(1).numpy(), minlength=self.cfg.data.num_classes).tolist()
        self.last = info
        return z

    def distill(self, targets: torch.Tensor) -> float:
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
        losses = []
        for _ in range(cfg.distill_epochs):
            for x, idx in loader:
                x = x.to(self.device, non_blocking=True)
                with autocast(self.device, amp):
                    out = self.model(x)
                loss = self.kd_loss(out.float(), targets[idx.to(self.device)])
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                losses.append(loss.item())
        self.round += 1
        return float(np.mean(losses))

    def step(self, updates: list[LogitUpdate]) -> float:
        return self.distill(self.aggregate(updates))
