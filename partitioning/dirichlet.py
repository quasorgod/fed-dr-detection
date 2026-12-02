"""FR1 — Non-IID data partitioning (Dirichlet label skew) + validation metrics."""
from __future__ import annotations

import os

import numpy as np
from sklearn.model_selection import train_test_split

from common.utils import load_json, save_json


def dirichlet_partition(labels: np.ndarray, num_nodes: int, alpha: float, seed: int):
    """Per-class Dirichlet split. Returns list of index arrays (one per node)."""
    rng = np.random.default_rng(seed)
    num_classes = int(labels.max()) + 1
    node_idx = [[] for _ in range(num_nodes)]
    for c in range(num_classes):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        props = rng.dirichlet(alpha * np.ones(num_nodes))
        cuts = (np.cumsum(props) * len(idx)).astype(int)[:-1]
        for k, part in enumerate(np.split(idx, cuts)):
            node_idx[k].extend(part.tolist())
    return [np.array(sorted(ix), dtype=np.int64) for ix in node_idx]


def stratified_split(idx: np.ndarray, labels: np.ndarray, test_size: float, seed: int):
    """80/20 stratified split; classes with <2 samples go to train (can't stratify)."""
    y = labels[idx]
    cls, cnt = np.unique(y, return_counts=True)
    rare = np.isin(y, cls[cnt < 2])
    try:
        tr, te = train_test_split(idx[~rare], test_size=test_size, random_state=seed,
                                  stratify=y[~rare])
    except ValueError:  # too few samples to stratify (tiny smoke datasets)
        tr, te = train_test_split(idx[~rare], test_size=test_size, random_state=seed)
    return np.sort(np.concatenate([tr, idx[rare]])), np.sort(te)


def split_node(idx: np.ndarray, labels: np.ndarray, test_size: float, val_size: float, seed: int):
    """train / val / test. test_size and val_size are fractions of the node's data.
    val is used for ALL tuning and per-round monitoring; test only for final numbers."""
    rest, te = stratified_split(idx, labels, test_size, seed)
    if not val_size:
        return rest, np.array([], dtype=np.int64), te
    tr, va = stratified_split(rest, labels, val_size / (1 - test_size), seed + 1)
    return tr, va, te


def heterogeneity_metrics(labels: np.ndarray, node_idx, num_classes: int):
    g = np.bincount(labels, minlength=num_classes) / len(labels)
    out = {}
    for k, ix in enumerate(node_idx):
        cnt = np.bincount(labels[ix], minlength=num_classes)
        p = cnt / max(cnt.sum(), 1)
        nz = p > 0
        out[f"node_{k + 1}"] = {
            "total": int(cnt.sum()),
            "class_counts": cnt.tolist(),
            "kl_vs_global": float(np.sum(p[nz] * np.log(p[nz] / g[nz]))),
            "l1_vs_uniform": float(np.abs(p - 1 / num_classes).sum()),
            "classes_gt_1pct": int((p > 0.01).sum()),
        }
    return out


def make_partitions(cfg, ids: np.ndarray, labels: np.ndarray, out_dir: str | None = None):
    """Returns {node_id: {"train": idx, "val": idx, "test": idx}} as index arrays into
    the bank, and writes partition_assignments.json + heterogeneity_metrics.json."""
    pc = cfg.partition
    val_size = pc.get("val_size", 0.0) or 0.0
    id_to_idx = {s: i for i, s in enumerate(ids)}
    if pc.file:  # reuse Phase-1 assignments
        raw = load_json(pc.file)
        parts = {}
        for node, v in raw.items():
            if isinstance(v, dict):
                parts[node] = {s: np.array([id_to_idx[i] for i in v.get(s, []) if i in id_to_idx],
                                           dtype=np.int64) for s in ("train", "val", "test")}
            else:  # plain list of ids -> split here
                ix = np.array([id_to_idx[i] for i in v if i in id_to_idx])
                tr, va, te = split_node(ix, labels, pc.test_size, val_size, cfg.seed)
                parts[node] = {"train": tr, "val": va, "test": te}
    else:
        node_idx = dirichlet_partition(labels, pc.num_nodes, pc.alpha, cfg.seed)
        parts = {}
        for k, ix in enumerate(node_idx):
            tr, va, te = split_node(ix, labels, pc.test_size, val_size, cfg.seed)
            parts[f"node_{k + 1}"] = {"train": tr, "val": va, "test": te}

    all_nodes = [np.concatenate([p["train"], p["val"], p["test"]]) for p in parts.values()]
    metrics = heterogeneity_metrics(labels, all_nodes, cfg.data.num_classes)
    out_dir = out_dir or pc.out_dir
    os.makedirs(out_dir, exist_ok=True)
    save_json(
        {n: {s: ids[p[s]].tolist() for s in ("train", "val", "test")} for n, p in parts.items()},
        os.path.join(out_dir, "partition_assignments.json"),
    )
    save_json(metrics, os.path.join(out_dir, "heterogeneity_metrics.json"))
    return parts, metrics
