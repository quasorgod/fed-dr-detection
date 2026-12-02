"""NFR1 / TC-NFR-1.1 — Gradient Inversion Attack (Geiping et al. 2020, "Inverting
Gradients"), run against what each protocol would expose for ONE private image
(batch size 1 = the attacker's best case):

  fedavg_gradient : raw gradient of the loss            (what FedAvg/FedSGD leaks)
  dp_gradient_r1  : clipped gradient + N(0, σ(0)²C²)    (DP-SGD, first round)
  dp_gradient_rT  : clipped gradient + N(0, σ(T-1)²C²)  (DP-SGD, last round, least noise)
  fedkd_logits    : the image's own 5 logits -> model inversion. Strictly MORE than
                    FedKD actually sends (nodes only send logits of PUBLIC images).

The attacker knows the model weights and the true label. Success metric = SSIM
between the private image and the reconstruction; target is SSIM < 0.30.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from common.data import denormalize
from common.model import build_model
from common.utils import save_json
from nodes.privacy import AdaptivePrivacyConfig


# ---------------------------------------------------------------- SSIM / PSNR
def _gauss(size=11, sigma=1.5, device="cpu"):
    g = torch.exp(-((torch.arange(size, device=device) - size // 2) ** 2) / (2 * sigma ** 2))
    g = (g / g.sum())[:, None] @ (g / g.sum())[None, :]
    return g.expand(3, 1, size, size).contiguous()


def ssim(a: torch.Tensor, b: torch.Tensor) -> float:
    """a, b: [3,H,W] in [0,1]."""
    a, b = a[None].float(), b[None].float()
    w = _gauss(device=a.device)
    mu_a, mu_b = F.conv2d(a, w, groups=3), F.conv2d(b, w, groups=3)
    s_aa = F.conv2d(a * a, w, groups=3) - mu_a ** 2
    s_bb = F.conv2d(b * b, w, groups=3) - mu_b ** 2
    s_ab = F.conv2d(a * b, w, groups=3) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (s_aa + s_bb + c2))
    return float(m.mean())


def psnr(a, b) -> float:
    mse = float(((a - b) ** 2).mean())
    return 99.0 if mse == 0 else 10 * math.log10(1 / mse)


def _tv(x):
    return (x[..., 1:, :] - x[..., :-1, :]).abs().mean() + (x[..., :, 1:] - x[..., :, :-1]).abs().mean()


# ---------------------------------------------------------------- attacks
def _grads(model, x, y, create_graph=False):
    params = [p for p in model.parameters() if p.requires_grad]
    loss = F.cross_entropy(model(x), y)
    return torch.autograd.grad(loss, params, create_graph=create_graph)


def _dp_release(grads, C, sigma):
    norm = torch.sqrt(sum((g ** 2).sum() for g in grads))
    f = min(1.0, C / (float(norm) + 1e-6))
    return [g * f + torch.randn_like(g) * sigma * C for g in grads]


def invert_gradient(model, observed, y, shape, iters, lr, tv_w, device):
    x = torch.randn(shape, device=device, requires_grad=True)
    opt = torch.optim.Adam([x], lr=lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(iters * f) for f in (.375, .625, .875)], .1)
    for _ in range(iters):
        opt.zero_grad()
        g = _grads(model, x, y, create_graph=True)
        dot = sum((a * b).sum() for a, b in zip(g, observed))
        na = torch.sqrt(sum((a ** 2).sum() for a in g))
        nb = torch.sqrt(sum((b ** 2).sum() for b in observed))
        loss = 1 - dot / (na * nb + 1e-12) + tv_w * _tv(x)
        loss.backward()
        x.grad.sign_()   # signed gradients, as in Geiping et al.
        opt.step()
        sched.step()
    return x.detach()


def invert_logits(model, target_logits, shape, iters, lr, tv_w, device):
    x = torch.randn(shape, device=device, requires_grad=True)
    opt = torch.optim.Adam([x], lr=lr)
    for _ in range(iters):
        opt.zero_grad()
        loss = F.mse_loss(model(x), target_logits) + tv_w * _tv(x)
        loss.backward()
        opt.step()
    return x.detach()


def attack_control(iters: int = 300, sigma: float = 1.5, C: float = 1.0) -> dict:
    """Positive control: the same attack on a small sigmoid CNN (the DLG setting,
    where gradient inversion is known to work). Proves the attack implementation
    recovers images from raw gradients, so a low SSIM under DP really means DP
    stopped it, not that the attack was broken."""
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Conv2d(3, 12, 5, padding=2, stride=2), torch.nn.Sigmoid(),
        torch.nn.Conv2d(12, 12, 5, padding=2, stride=2), torch.nn.Sigmoid(),
        torch.nn.Conv2d(12, 12, 5, padding=2), torch.nn.Sigmoid(),
        torch.nn.Flatten(), torch.nn.Linear(12 * 8 * 8, 5))
    yy, xx = np.mgrid[:32, :32]
    img = np.stack([xx / 31, yy / 31, ((xx - 16) ** 2 + (yy - 16) ** 2 < 80) * 1.0]).astype(np.float32)
    x, y = torch.tensor(img)[None], torch.tensor([2])
    g = [t.detach() for t in _grads(net, x, y)]
    out = {}
    for name, obs in (("raw_gradient", g), (f"dp_sigma_{sigma}", _dp_release(g, C, sigma))):
        r = invert_gradient(net, obs, y, x.shape, iters, 0.1, 1e-4, "cpu")
        out[name] = ssim(x[0], r[0].clamp(0, 1))
    return out


def run_gia(exp, checkpoint: str | None = None) -> dict:
    cfg, dev = exp.cfg, exp.device
    g = cfg.gia
    model = build_model(cfg).to(dev)
    if checkpoint:
        model.load_state_dict(torch.load(checkpoint, map_location=dev))
    model.eval()
    pcfg = AdaptivePrivacyConfig.from_cfg(cfg.dp)
    sig_first, sig_last = pcfg.sigma(0), pcfg.sigma(cfg.train.rounds - 1)
    node = next(iter(exp.node_data.values()))
    from common.data import build_transforms
    tf = build_transforms(False)
    out_dir = os.path.join(exp.run_dir, "gia")
    os.makedirs(out_dir, exist_ok=True)
    results = {k: [] for k in ("fedavg_gradient", "dp_gradient_r1", "dp_gradient_rT", "fedkd_logits")}
    panels = []
    torch.manual_seed(cfg.seed)
    with sdpa_kernel(SDPBackend.MATH):  # double-backward needs the math attention kernel
        for i in range(g.num_targets):
            x = tf(node["train_x"][i])[None].to(dev)
            y = torch.tensor([int(node["train_y"][i])], device=dev)
            true_g = [t.detach() for t in _grads(model, x, y)]
            recs = {
                "fedavg_gradient": invert_gradient(model, true_g, y, x.shape, g.iters, g.lr, g.tv_weight, dev),
                "dp_gradient_r1": invert_gradient(model, _dp_release(true_g, pcfg.max_grad_norm, sig_first),
                                                  y, x.shape, g.iters, g.lr, g.tv_weight, dev),
                "dp_gradient_rT": invert_gradient(model, _dp_release(true_g, pcfg.max_grad_norm, sig_last),
                                                  y, x.shape, g.iters, g.lr, g.tv_weight, dev),
                "fedkd_logits": invert_logits(model, model(x).detach(), x.shape, g.iters, g.lr,
                                              g.tv_weight, dev),
            }
            orig = denormalize(x[0])
            row = [orig]
            for k, r in recs.items():
                rr = denormalize(r[0])
                results[k].append({"ssim": ssim(orig, rr), "psnr": psnr(orig, rr)})
                row.append(rr)
            panels.append(row)
            print(f"[GIA] target {i}: " + ", ".join(
                f"{k}={results[k][-1]['ssim']:.3f}" for k in results), flush=True)

    summary = {k: {"mean_ssim": float(np.mean([r["ssim"] for r in v])),
                   "max_ssim": float(np.max([r["ssim"] for r in v])),
                   "mean_psnr": float(np.mean([r["psnr"] for r in v])), "per_target": v}
               for k, v in results.items()}
    thr = g.ssim_threshold
    summary["sigma_r1"], summary["sigma_rT"] = sig_first, sig_last
    summary["attack_control_small_cnn"] = attack_control(sigma=sig_first)
    print(f"[GIA] positive control (small CNN): {summary['attack_control_small_cnn']}", flush=True)
    summary["threshold"] = thr
    summary["TC-NFR-1.1_pass"] = all(summary[k]["max_ssim"] < thr for k in
                                     ("dp_gradient_r1", "dp_gradient_rT", "fedkd_logits"))
    save_json(summary, os.path.join(out_dir, "gia_results.json"))
    _save_grid(panels, list(results), os.path.join(out_dir, "gia_reconstructions.png"), summary)
    return summary


def _save_grid(panels, names, path, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = ["private image"] + names
    fig, axes = plt.subplots(len(panels), len(cols), figsize=(2.6 * len(cols), 2.7 * len(panels)),
                             squeeze=False)
    for r, row in enumerate(panels):
        for c, img in enumerate(row):
            ax = axes[r][c]
            ax.imshow(img.permute(1, 2, 0).cpu().numpy())
            ax.axis("off")
            if r == 0:
                t = cols[c] if c == 0 else f"{cols[c]}\nSSIM {summary[cols[c]]['mean_ssim']:.2f}"
                ax.set_title(t, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
