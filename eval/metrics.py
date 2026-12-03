"""FR6 / NFR3 — evaluation metrics."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)

from common.utils import CLASS_NAMES


@torch.no_grad()
def predict(model, loader, device, amp: bool = True):
    from common.utils import autocast
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        with autocast(device, amp):
            ps.append(model(x.to(device)).argmax(1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def compute_metrics(y, p, num_classes: int = 5) -> dict:
    labels = list(range(num_classes))
    prec, rec, f1, sup = precision_recall_fscore_support(y, p, labels=labels, zero_division=0)
    present = sup > 0
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, labels=labels, average="macro", zero_division=0)),
        "macro_f1_present": float(f1[present].mean()) if present.any() else 0.0,
        "qwk": float(cohen_kappa_score(y, p, weights="quadratic")) if len(set(y)) > 1 else 0.0,
        # extra (not a report target): referable DR = Moderate or worse
        "referable_accuracy": float(((y >= 2) == (p >= 2)).mean()),
        "zero_recall_classes": [CLASS_NAMES[c] for c in labels if sup[c] > 0 and rec[c] == 0],
        "per_class": {CLASS_NAMES[c]: {"precision": float(prec[c]), "recall": float(rec[c]),
                                       "f1": float(f1[c]), "support": int(sup[c])}
                      for c in labels},
        "confusion_matrix": confusion_matrix(y, p, labels=labels).tolist(),
        "n": int(len(y)),
    }


def evaluate(model, node_loaders: dict, device, num_classes: int = 5) -> dict:
    """Per-node held-out 20% splits + pooled ('global')."""
    out, Y, P = {}, [], []
    for nid, loader in node_loaders.items():
        y, p = predict(model, loader, device)
        out[nid] = compute_metrics(y, p, num_classes)
        Y.append(y)
        P.append(p)
    out["global"] = compute_metrics(np.concatenate(Y), np.concatenate(P), num_classes)
    return out


@torch.no_grad()
def predict_logits(model, loader, device, amp: bool = True):
    from common.utils import autocast
    model.eval()
    ys, zs = [], []
    for x, y in loader:
        with autocast(device, amp):
            zs.append(model(x.to(device)).float().cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(zs)


def _pooled_logits(model, loaders: dict, device):
    Y, Z = [], []
    for loader in loaders.values():
        y, z = predict_logits(model, loader, device)
        Y.append(y)
        Z.append(z)
    return np.concatenate(Y), torch.cat(Z)


def posthoc_logit_adjust(model, val_loaders: dict, test_loaders: dict, device, prior,
                         taus=(0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)) -> dict:
    """Post-hoc logit adjustment (Menon et al. 2021): z_c - tau*log(prior_c).
    tau is chosen on the VALIDATION split (max macro-F1, QWK as tie-break) and then
    applied once to TEST. Pure post-processing of the trained model's outputs:
    no extra privacy cost, no retraining."""
    prior = torch.tensor(np.asarray(prior, dtype=np.float64) / np.sum(prior), dtype=torch.float32)
    logp = torch.log(prior.clamp_min(1e-6))
    yv, zv = _pooled_logits(model, val_loaders, device)
    best = None
    for t in taus:
        m = compute_metrics(yv, (zv - t * logp).argmax(1).numpy())
        key = (round(m["macro_f1"], 4), round(m["qwk"], 4))
        if best is None or key > best[0]:
            best = (key, t, m)
    _, tau, val_m = best
    yt, zt = _pooled_logits(model, test_loaders, device)
    test_m = compute_metrics(yt, (zt - tau * logp).argmax(1).numpy())
    return {"tau": float(tau), "prior": prior.tolist(), "val": val_m, "test": test_m}
