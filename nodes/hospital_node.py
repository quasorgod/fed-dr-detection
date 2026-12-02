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
from common.model import all_trainable, build_model, train_mode, trainable_params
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
        self.public_ds = None
        self._teacher = None
        self._n_received = 0
        self.last_digest_loss = None

    # ------------------------------------------------------------------ comms
    def attach_public(self, public_ds):
        """The shared unlabeled public batch (same images the logits are computed on)."""
        self.public_ds = public_ds

    def receive_global(self, msg: GlobalModelUpdate):
        """train.local_init:
          global (report): overwrite the local model with the global weights.
          digest         : keep the local model across rounds and distil the received
                           global model's knowledge into it on the PUBLIC batch
                           (FedMD/DS-FL 'digest' step). Touches no private data, so it
                           costs no privacy budget. First round still loads the weights.
        """
        mode = self.cfg.train.get("local_init", "global")
        self._n_received += 1
        if mode == "global" or self._n_received == 1:
            self.model.load_state_dict(msg.model_state_dict)
            return
        if mode != "digest":
            raise ValueError(f"unknown train.local_init={mode}")
        if self.public_ds is None:
            raise RuntimeError("digest mode needs attach_public() first")
        self.last_digest_loss = self._digest(msg.model_state_dict)

    def _digest(self, global_state) -> float:
        from server.fedkd import FedKDLoss
        cfg, dev = self.cfg, self.device
        if self._teacher is None:
            self._teacher = build_model(cfg).to(dev)
        self._teacher.load_state_dict(global_state)
        self._teacher.eval()
        amp = cfg.train.get("amp", False)
        loader = DataLoader(self.public_ds, batch_size=cfg.fedkd.distill_batch_size, shuffle=True,
                            num_workers=cfg.data.num_workers, pin_memory=dev.type == "cuda")
        kd = FedKDLoss(cfg.fedkd.temperature)
        # public data only -> may update the whole network at no privacy cost
        with all_trainable(self.model, cfg.fedkd.get("public_trains_all", False)):
            return self._digest_loop(loader, kd, amp)

    def _digest_loop(self, loader, kd, amp) -> float:
        cfg, dev = self.cfg, self.device
        opt = torch.optim.AdamW(trainable_params(self.model),
                                lr=cfg.train.get("digest_lr", cfg.fedkd.distill_lr),
                                weight_decay=cfg.train.weight_decay)
        scaler = make_scaler(dev, amp)
        train_mode(self.model)
        losses = []
        for _ in range(cfg.train.get("digest_epochs", 1)):
            for x, _ in loader:
                x = x.to(dev, non_blocking=True)
                with torch.no_grad(), autocast(dev, amp):
                    t = self._teacher(x).float()
                with autocast(dev, amp):
                    s = self.model(x)
                loss = kd(s.float(), t)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                losses.append(loss.item())
        return float(np.mean(losses)) if losses else None

    def epsilon(self) -> float:
        return self.privacy.epsilon() if self.privacy else float("inf")

    def projected_epsilon(self, sigma: float) -> float:
        steps = self.steps_per_epoch * self.cfg.train.local_epochs
        return self.privacy.projected_epsilon(sigma, self.sample_rate, steps)

    # ------------------------------------------------------------------ FR2
    def local_train(self, sigma: float | None) -> dict:
        cfg = self.cfg
        train_mode(self.model)
        lr = (cfg.dp.get("lr") or cfg.train.lr) if self.dp else cfg.train.lr
        opt = torch.optim.AdamW(trainable_params(self.model), lr=lr,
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
