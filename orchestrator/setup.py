"""Shared experiment setup: data -> FR1 partitions -> per-node feature skew ->
hospital nodes, public batch, evaluation loaders, run directory/logging."""
from __future__ import annotations

import copy
import csv
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from common.config import dump_config
from common.data import (ArrayDataset, apply_profile_batch, build_transforms,
                         load_public_bank, load_train_bank)
from common.utils import get_device, seed_everything
from partitioning.dirichlet import make_partitions


class Experiment:
    def __init__(self, cfg, run_name: str | None = None):
        self.cfg = cfg
        seed_everything(cfg.seed)
        self.device = get_device(cfg.device)
        self.run_name = run_name or cfg.run_name
        self.run_dir = os.path.join(cfg.output.results_dir, self.run_name)
        self.ckpt_dir = os.path.join(cfg.output.checkpoint_dir, self.run_name)
        os.makedirs(self.run_dir, exist_ok=True)
        os.makedirs(self.ckpt_dir, exist_ok=True)
        dump_config(cfg, os.path.join(self.run_dir, "config_used.yaml"))

        t0 = time.time()
        bank = load_train_bank(cfg)
        self.dedup_stats = None
        if cfg.data.get("dedup", False):
            from common.data import ImageBank
            from partitioning.dedup import dedup_labeled
            keep, self.dedup_stats = dedup_labeled(bank.images, bank.labels,
                                                   cfg.data.get("dedup_threshold", 10))
            bank = ImageBank(bank.ids[keep], bank.images[keep], bank.labels[keep])
            print(f"[dedup] {self.dedup_stats}", flush=True)
        self.parts, self.het_metrics = make_partitions(cfg, bank.ids, bank.labels,
                                                       os.path.join(self.run_dir, "partitions"))
        profiles = list(cfg.heterogeneity.profiles)
        if len(profiles) < len(self.parts):
            raise ValueError("heterogeneity.profiles needs one entry per node")
        self.node_data = {}
        for k, (nid, p) in enumerate(self.parts.items()):
            prof = profiles[k]
            self.node_data[nid] = {
                "profile": prof,
                "train_x": apply_profile_batch(bank.images[p["train"]], prof, cfg.heterogeneity),
                "train_y": bank.labels[p["train"]],
                "val_x": apply_profile_batch(bank.images[p["val"]], prof, cfg.heterogeneity),
                "val_y": bank.labels[p["val"]],
                "test_x": apply_profile_batch(bank.images[p["test"]], prof, cfg.heterogeneity),
                "test_y": bank.labels[p["test"]],
            }
        pub = load_public_bank(cfg, bank)
        pub_images = pub.images
        self.public_overlap_removed = 0
        if cfg.data.get("dedup", False) and not cfg.data.synthetic:
            from partitioning.dedup import drop_overlaps
            keep = drop_overlaps(pub_images, bank.images, cfg.data.get("dedup_threshold", 10))
            self.public_overlap_removed = int(len(pub_images) - len(keep))
            pub_images = pub_images[keep]
        self.public_ds = ArrayDataset(pub_images, None, build_transforms(False))
        self.setup_seconds = time.time() - t0

    def loader_kwargs(self):
        return dict(num_workers=self.cfg.data.num_workers,
                    pin_memory=self.device.type == "cuda")

    def public_loader(self):
        return DataLoader(self.public_ds, batch_size=64, shuffle=False, **self.loader_kwargs())

    def eval_loaders(self, split: str):
        tf = build_transforms(False)
        return {nid: DataLoader(ArrayDataset(d[f"{split}_x"], d[f"{split}_y"], tf), batch_size=64,
                                shuffle=False, **self.loader_kwargs())
                for nid, d in self.node_data.items() if len(d[f"{split}_y"])}

    def test_loaders(self):
        return self.eval_loaders("test")

    def monitor_loaders(self):
        """Per-round / per-epoch monitoring + any tuning: validation split if present.
        The test split is only evaluated once, at the end of a run."""
        has_val = all(len(d["val_y"]) for d in self.node_data.values())
        return self.eval_loaders("val" if has_val else "test"), ("val" if has_val else "test")

    def make_nodes(self, cfg=None):
        from nodes.hospital_node import HospitalNode
        cfg = cfg or self.cfg
        return [HospitalNode(nid, d["train_x"], d["train_y"], d["test_x"], d["test_y"], cfg,
                             self.device) for nid, d in self.node_data.items()]

    def pooled_train(self):
        x = np.concatenate([d["train_x"] for d in self.node_data.values()])
        y = np.concatenate([d["train_y"] for d in self.node_data.values()])
        return x, y

    def variant_cfg(self, **dotted):
        from common.config import _to_cfg, set_dotted
        d = copy.deepcopy(dict(self.cfg))
        for k, v in dotted.items():
            set_dotted(d, k.replace("__", "."), v)
        return _to_cfg(d)


class RoundLogger:
    def __init__(self, path):
        self.path, self.rows = path, []

    def log(self, row: dict):
        self.rows.append(row)
        keys = list(dict.fromkeys(k for r in self.rows for k in r))
        with open(self.path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(self.rows)
        print("  " + " | ".join(f"{k}={_fmt(v)}" for k, v in row.items()), flush=True)


def _fmt(v):
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def peak_vram_gb(device) -> float | None:
    if device.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated(device) / 1024 ** 3
