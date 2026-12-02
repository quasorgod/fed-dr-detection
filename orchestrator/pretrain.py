"""Public pretraining on EyePACS 2015 (35,126 labelled fundus photos, CC0 Kaggle copy).

EyePACS is public data from a different source (US screening programme) than the
APTOS hospitals (India), so training on it costs no privacy budget and cannot leak
APTOS test images. The resulting checkpoint is the starting point for every
federated run (model.init_checkpoint). Monitoring uses an EyePACS hold-out; APTOS
validation accuracy is also logged, only as a transfer indicator (no selection on it).
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from common.data import StreamingFundusDataset, build_transforms, find_pretrain_files
from common.model import build_model, trainable_params
from common.utils import autocast, make_scaler, save_json
from eval.metrics import compute_metrics, evaluate, predict
from orchestrator.setup import RoundLogger, peak_vram_gb


def run_pretrain(exp) -> dict:
    cfg = exp.variant_cfg(**{"dp.enabled": False, "model.init_checkpoint": None})
    pc, dev = cfg.pretrain, exp.device
    paths, labels = find_pretrain_files(pc.get("root", "auto"))
    if pc.get("max_images"):
        paths, labels = paths[: pc.max_images], labels[: pc.max_images]
    tr, ho = train_test_split(np.arange(len(paths)), test_size=pc.get("holdout", 0.05),
                              random_state=cfg.seed, stratify=labels)
    size = cfg.data.img_size
    kw = dict(num_workers=cfg.data.num_workers, pin_memory=dev.type == "cuda")
    train_dl = DataLoader(StreamingFundusDataset(paths[tr], labels[tr], size,
                                                 build_transforms(True, True)),
                          batch_size=pc.batch_size, shuffle=True, drop_last=True,
                          persistent_workers=cfg.data.num_workers > 0, **kw)
    ho_dl = DataLoader(StreamingFundusDataset(paths[ho], labels[ho], size, build_transforms(False)),
                       batch_size=128, shuffle=False, **kw)
    aptos_val, split = exp.monitor_loaders()

    model = build_model(cfg).to(dev)
    # Public data: let BatchNorm adapt its statistics to fundus images here. They are
    # frozen again (momentum 0, eval mode) in every later private/federated phase.
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    for m in bns:
        m.momentum = 0.1
    E = pc.epochs
    opt = torch.optim.AdamW(trainable_params(model), lr=pc.lr, weight_decay=cfg.train.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=pc.lr, total_steps=E * len(train_dl),
                                                pct_start=0.1)
    scaler = make_scaler(dev, True)
    logger = RoundLogger(os.path.join(exp.run_dir, "rounds.csv"))
    print(f"[pretrain] EyePACS train={len(tr)} holdout={len(ho)} | epochs={E} | "
          f"class counts={np.bincount(labels, minlength=5).tolist()}", flush=True)
    t_start = time.time()
    for ep in range(E):
        t0 = time.time()
        model.train()  # BN in training mode: public data only
        losses = []
        for x, y in train_dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with autocast(dev, True):
                loss = F.cross_entropy(model(x), y, label_smoothing=pc.get("label_smoothing", 0.05))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        yh, ph = predict(model, ho_dl, dev)
        m_ho = compute_metrics(yh, ph)
        m_ap = evaluate(model, aptos_val, dev)["global"]
        logger.log({"round": ep + 1, "loss": float(np.mean(losses)),
                    "eyepacs_acc": m_ho["accuracy"], "eyepacs_qwk": m_ho["qwk"],
                    f"aptos_{split}_acc": m_ap["accuracy"], f"aptos_{split}_qwk": m_ap["qwk"],
                    "epoch_seconds": time.time() - t0})
    out = pc.get("out", os.path.join(exp.ckpt_dir, "eyepacs_pretrained.pt"))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    torch.save(model.state_dict(), out)
    summary = {"mode": "pretrain_eyepacs", "epochs": E, "checkpoint": out,
               "n_train": int(len(tr)), "n_holdout": int(len(ho)),
               "eyepacs_holdout": m_ho, f"aptos_{split}_transfer": m_ap,
               "total_train_seconds": time.time() - t_start, "peak_vram_gb": peak_vram_gb(dev)}
    save_json(summary, os.path.join(exp.run_dir, "pretrain_summary.json"))
    print(f"[pretrain] saved {out}", flush=True)
    return summary
