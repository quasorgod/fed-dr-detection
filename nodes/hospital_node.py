"""FR2 — Hospital node: local MobileViT-S training under adaptive DP-SGD, then
logits on the shared public batch. Private images, labels and the local model
never leave this object; only LogitUpdate does."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from opacus.data_loader import DPDataLoader
from torch.utils.data import DataLoader

from common.data import ArrayDataset, build_transforms
from common.model import build_model, train_mode, trainable_params
from common.utils import autocast, make_scaler
from nodes.privacy import AdaptivePrivacyConfig, GradientPrivacyManager
from orchestrator.messages import GlobalModelUpdate, LogitUpdate, WeightUpdate


class HospitalNode:
    def __init__(self, node_id, train_imgs, train_labels, test_imgs, test_labels, cfg, device):
        self.node_id, self.cfg, self.device = node_id, cfg, device
        self.n_train = len(train_imgs)
        self.class_counts = np.bincount(train_labels, minlength=cfg.data.num_classes).tolist()
        self.train_ds = ArrayDataset(train_imgs, train_labels, build_transforms(True, cfg.train.augment))
        self.test_ds = ArrayDataset(test_imgs, test_labels, build_transforms(False))
        self.model = build_model(cfg).to(device)
        bs = (cfg.dp.get("batch_size") or cfg.train.batch_size) if cfg.dp.enabled else cfg.train.batch_size
        self.sample_rate = min(1.0, bs / self.n_train)
        self.expected_batch = self.sample_rate * self.n_train
        base = DataLoader(self.train_ds, batch_size=bs, shuffle=True, drop_last=False,
                          num_workers=cfg.data.num_workers, pin_memory=device.type == "cuda")
        self.dp = cfg.dp.enabled
        if self.dp:
            self.privacy = GradientPrivacyManager(
                self.model, AdaptivePrivacyConfig.from_cfg(cfg.dp), cfg.dp.microbatch)
            # Poisson sampling — required for the RDP subsampling guarantee
            self.loader = DPDataLoader.from_data_loader(base)
        else:
            self.privacy = None
            self.loader = base
        self.steps_per_epoch = len(self.loader)

    # ------------------------------------------------------------------ comms
    def receive_global(self, msg: GlobalModelUpdate):
        self.model.load_state_dict(msg.model_state_dict)

    def epsilon(self) -> float:
        return self.privacy.epsilon() if self.privacy else float("inf")

    def projected_epsilon(self, sigma: float) -> float:
        steps = self.steps_per_epoch * self.cfg.train.local_epochs
        return self.privacy.projected_epsilon(sigma, self.sample_rate, steps)

    # ------------------------------------------------------------------ FR2
    def local_train(self, sigma: float | None) -> dict:
        cfg = self.cfg
        train_mode(self.model)
        opt = torch.optim.AdamW(trainable_params(self.model), lr=cfg.train.lr,
                                weight_decay=cfg.train.weight_decay)
        amp = cfg.train.get("amp", False)
        scaler = make_scaler(self.device, amp)
        losses, gnorms = [], []
        for _ in range(cfg.train.local_epochs):
            for x, y in self.loader:
                x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
                if self.dp:
                    g, l = self.privacy.dp_step(x, y, opt, sigma, self.sample_rate,
                                                self.expected_batch)
                    gnorms.append(g)
                    if l is not None:
                        losses.append(l)
                else:
                    opt.zero_grad(set_to_none=True)
                    with autocast(self.device, amp):
                        loss = F.cross_entropy(self.model(x), y)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    losses.append(loss.item())
        mean_loss = float(np.mean(losses)) if losses else float("nan")
        return {"loss": mean_loss, "finite": bool(math.isfinite(mean_loss)),
                "grad_norm": float(np.mean(gnorms)) if gnorms else None,
                "epsilon": self.epsilon() if self.dp else None}

    @torch.no_grad()
    def compute_logits(self, public_loader) -> LogitUpdate:
        self.model.eval()
        with autocast(self.device, self.cfg.train.get("amp", False)):
            out = torch.cat([self.model(x.to(self.device)).float().cpu() for x, _ in public_loader])
        need = (self.cfg.fedlc.prior_source == "class_counts"
                or self.cfg.fedkd.get("node_weighting") == "class_counts")
        cc = self.class_counts if need else None
        return LogitUpdate(self.node_id, out, self.n_train, cc)

    def weight_update(self) -> WeightUpdate:          # FedAvg baseline only
        return WeightUpdate(self.node_id, {k: v.detach().clone() for k, v in
                                           self.model.state_dict().items()}, self.n_train)
