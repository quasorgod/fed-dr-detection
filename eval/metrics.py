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
