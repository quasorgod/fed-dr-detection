from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common.utils import CLASS_NAMES  # noqa: E402


def plot_rounds(rows: list[dict], path: str):
    if not rows:
        return
    r = [row["round"] for row in rows]
    has_eps = rows[0].get("eps_max_node") is not None
    fig, axes = plt.subplots(1, 2 if has_eps else 1, figsize=(12 if has_eps else 6, 4))
    ax = axes[0] if has_eps else axes
    for k in ("acc", "macro_f1", "qwk", "referable_acc"):
        if k in rows[0]:
            ax.plot(r, [row[k] for row in rows], marker="o", ms=3, label=k)
    ax.set_xlabel("round / epoch"); ax.set_ylim(0, 1); ax.grid(alpha=.3); ax.legend()
    ax.set_title("Global model on held-out test")
    if has_eps:
        ax2 = axes[1]
        ax2.plot(r, [row["eps_max_node"] for row in rows], marker="o", ms=3, label="ε (worst node)")
        ax2.set_xlabel("round"); ax2.set_ylabel("ε"); ax2.grid(alpha=.3)
        ax3 = ax2.twinx()
        ax3.plot(r, [row["sigma"] for row in rows], color="tab:orange", ls="--", label="σ(t)")
        ax3.set_ylabel("σ")
        ax2.set_title("Privacy budget and noise schedule")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_confusion(cm, path: str, title: str = ""):
    cm = np.array(cm)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(5), CLASS_NAMES, rotation=35, ha="right")
    ax.set_yticks(range(5), CLASS_NAMES)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if norm[i, j] > .5 else "black", fontsize=9)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=.046)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
