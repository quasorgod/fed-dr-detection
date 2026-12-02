"""FR6 baselines: centralized (pooled, non-private) and FedAvg (weight sharing)."""
from __future__ import annotations

import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common.data import ArrayDataset, build_transforms
from common.model import build_model, train_mode, trainable_params
from common.utils import autocast, make_scaler
from common.utils import save_json
from eval.metrics import evaluate
from eval.plots import plot_confusion, plot_rounds
from orchestrator.messages import GlobalModelUpdate
from orchestrator.setup import Experiment, RoundLogger, peak_vram_gb


def run_centralized(exp: Experiment) -> dict:
    cfg, dev = exp.variant_cfg(**{"dp.enabled": False}), exp.device  # non-private: full fine-tune
    x, y = exp.pooled_train()
    loader = DataLoader(ArrayDataset(x, y, build_transforms(True, cfg.train.augment)),
                        batch_size=cfg.train.batch_size, shuffle=True, **exp.loader_kwargs())
    model = build_model(cfg).to(dev)
    E = cfg.baselines.centralized_epochs
    opt = torch.optim.AdamW(trainable_params(model), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    amp = cfg.train.get("amp", False)
    scaler = make_scaler(dev, amp)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=E * len(loader))
    logger = RoundLogger(os.path.join(exp.run_dir, "rounds.csv"))
    tests = exp.test_loaders()
    mons, split = exp.monitor_loaders()
    t_start = time.time()
    for ep in range(E):
        t0 = time.time()
        train_mode(model)
        losses = []
        for xb, yb in loader:
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            with autocast(dev, amp):
                loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        m = evaluate(model, mons, dev, cfg.data.num_classes)["global"]
        logger.log({"round": ep + 1, "split": split, "loss": float(np.mean(losses)), "acc": m["accuracy"],
                    "macro_f1": m["macro_f1"], "qwk": m["qwk"],
                    "referable_acc": m["referable_accuracy"], "round_seconds": time.time() - t0})
    metrics = evaluate(model, tests, dev, cfg.data.num_classes)
    val_metrics = evaluate(model, mons, dev, cfg.data.num_classes) if split == "val" else None
    torch.save(model.state_dict(), os.path.join(exp.ckpt_dir, "centralized_final.pt"))
    summary = {"mode": "centralized", "epochs": E, "total_train_seconds": time.time() - t_start,
               "peak_vram_gb": peak_vram_gb(dev), "metrics": metrics, "val_metrics": val_metrics}
    save_json(summary, os.path.join(exp.run_dir, "final_metrics.json"))
    plot_rounds(logger.rows, os.path.join(exp.run_dir, "curves.png"))
    plot_confusion(metrics["global"]["confusion_matrix"],
                   os.path.join(exp.run_dir, "confusion_matrix.png"), "centralized")
    return summary


@torch.no_grad()
def _weighted_average(updates):
    n = sum(u.sample_count for u in updates)
    avg = {}
    for k, v in updates[0].state_dict.items():
        if v.is_floating_point():
            avg[k] = sum((u.sample_count / n) * u.state_dict[k].float() for u in updates).to(v.dtype)
        else:
            avg[k] = v.clone()
    return avg


def run_fedavg(exp: Experiment) -> dict:
    """FedAvg (McMahan et al.) — nodes upload full weights each round."""
    cfg = exp.variant_cfg(**{"dp.enabled": bool(exp.cfg.baselines.fedavg_dp),
                             "train.local_init": "global"})  # FedAvg always loads the average
    dev = exp.device
    nodes = exp.make_nodes(cfg)
    global_model = build_model(cfg).to(dev)
    tests = exp.test_loaders()
    mons, split = exp.monitor_loaders()
    logger = RoundLogger(os.path.join(exp.run_dir, "rounds.csv"))
    from nodes.privacy import AdaptivePrivacyConfig
    pcfg = AdaptivePrivacyConfig.from_cfg(cfg.dp)
    t_start = time.time()
    stop_reason = "completed"
    for t in range(cfg.baselines.fedavg_rounds):
        sigma = pcfg.sigma(t) if cfg.dp.enabled else None
        if cfg.dp.enabled and max(n.projected_epsilon(sigma) for n in nodes) > pcfg.eps_max:
            stop_reason = f"eps_max_reached_before_round_{t + 1}"
            break
        t0 = time.time()
        msg = GlobalModelUpdate(t, {k: v.clone() for k, v in global_model.state_dict().items()})
        updates, losses = [], {}
        for node in nodes:
            node.receive_global(msg)
            losses[node.node_id] = node.local_train(sigma)["loss"]
            updates.append(node.weight_update())
        global_model.load_state_dict(_weighted_average(updates))
        m = evaluate(global_model, mons, dev, cfg.data.num_classes)["global"]
        logger.log({"round": t + 1, "split": split, **{f"loss_{k}": v for k, v in losses.items()},
                    "acc": m["accuracy"], "macro_f1": m["macro_f1"], "qwk": m["qwk"],
                    "referable_acc": m["referable_accuracy"],
                    "uplink_bytes_per_node": max(u.payload_bytes() for u in updates),
                    "round_seconds": time.time() - t0})
    metrics = evaluate(global_model, tests, dev, cfg.data.num_classes)
    val_metrics = evaluate(global_model, mons, dev, cfg.data.num_classes) if split == "val" else None
    torch.save(global_model.state_dict(), os.path.join(exp.ckpt_dir, "fedavg_final.pt"))
    summary = {"mode": "fedavg" + ("+dp" if cfg.dp.enabled else ""), "stop_reason": stop_reason,
               "rounds_completed": len(logger.rows),
               "uplink_bytes_per_node_per_round": logger.rows[-1]["uplink_bytes_per_node"]
               if logger.rows else None,
               "total_train_seconds": time.time() - t_start,
               "peak_vram_gb": peak_vram_gb(dev), "metrics": metrics, "val_metrics": val_metrics}
    save_json(summary, os.path.join(exp.run_dir, "final_metrics.json"))
    plot_rounds(logger.rows, os.path.join(exp.run_dir, "curves.png"))
    plot_confusion(metrics["global"]["confusion_matrix"],
                   os.path.join(exp.run_dir, "confusion_matrix.png"), summary["mode"])
    return summary
