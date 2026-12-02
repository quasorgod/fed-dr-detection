"""MobileViT-S backbone made DP-SGD compatible.

DP-SGD needs per-sample gradients, which BatchNorm breaks (it mixes samples in a
batch). We swap every BatchNorm(Act) for GroupNorm (+ the same activation),
keeping the pretrained affine weights, and turn off in-place activations.
"""
from __future__ import annotations

import timm
import torch
import torch.nn as nn
from timm.layers import BatchNormAct2d


def _groups(c: int, max_groups: int) -> int:
    return max(g for g in range(1, max_groups + 1) if c % g == 0)


def bn_to_gn(module: nn.Module, max_groups: int = 32) -> nn.Module:
    for name, child in module.named_children():
        if isinstance(child, (BatchNormAct2d, nn.BatchNorm2d)):
            c = child.num_features
            gn = nn.GroupNorm(_groups(c, max_groups), c, eps=child.eps, affine=True)
            if child.affine:
                with torch.no_grad():
                    gn.weight.copy_(child.weight)
                    gn.bias.copy_(child.bias)
            if isinstance(child, BatchNormAct2d):
                gn = nn.Sequential(gn, child.drop, child.act)
            setattr(module, name, gn)
        else:
            bn_to_gn(child, max_groups)
    return module


TRAINABLE_PREFIXES = {
    "all": None,
    "head": ("head.",),
    "final": ("final_conv.", "head."),
    "last_stage": ("stages.4.", "final_conv.", "head."),
    "last_two_stages": ("stages.3.", "stages.4.", "final_conv.", "head."),
}


def apply_trainable(m: nn.Module, mode: str = "all") -> nn.Module:
    """Freeze everything except the chosen part (fewer DP-noised params = better
    signal-to-noise under DP-SGD). 'all' = report behaviour."""
    prefixes = TRAINABLE_PREFIXES[mode]
    for n, p in m.named_parameters():
        p.requires_grad = prefixes is None or n.startswith(prefixes)
    return m


def build_model(cfg) -> nn.Module:
    m = timm.create_model(
        cfg.model.name, pretrained=cfg.model.pretrained, num_classes=cfg.data.num_classes
    )
    if cfg.model.get("norm", "groupnorm") == "groupnorm":
        m = bn_to_gn(m, cfg.model.get("max_groups", 32))
    else:  # "frozen_bn": keep pretrained BatchNorm, always eval mode (per-sample, DP-safe)
        for mod in m.modules():
            if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                mod.momentum = 0.0  # running stats can never change
    for mod in m.modules():
        if hasattr(mod, "inplace"):
            mod.inplace = False
    ckpt = cfg.model.get("init_checkpoint")
    if ckpt:
        state = torch.load(ckpt, map_location="cpu")
        m.load_state_dict(state.get("model", state) if isinstance(state, dict) else state)
    # model.trainable limits what DP-SGD updates on PRIVATE data. Runs without DP
    # (centralized, FedAvg, no-DP ablations) always fine-tune the whole network.
    mode = cfg.model.get("trainable", "all") if cfg.dp.enabled else "all"
    return apply_trainable(m, mode)


def train_mode(m: nn.Module) -> nn.Module:
    """model.train(), but BatchNorm layers (if any) stay in eval mode, so they use
    frozen pretrained statistics and never mix samples within a batch."""
    m.train()
    for mod in m.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            mod.eval()
    return m


class all_trainable:
    """Context manager: temporarily make every parameter trainable (for steps on
    PUBLIC data only, e.g. distillation), then restore the previous flags."""

    def __init__(self, m: nn.Module, enabled: bool = True):
        self.m, self.enabled = m, enabled

    def __enter__(self):
        self.prev = [p.requires_grad for p in self.m.parameters()]
        if self.enabled:
            for p in self.m.parameters():
                p.requires_grad = True
        return self.m

    def __exit__(self, *a):
        for p, r in zip(self.m.parameters(), self.prev):
            p.requires_grad = r


def count_params(m: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad or not trainable_only)


def trainable_params(m: nn.Module):
    return [p for p in m.parameters() if p.requires_grad]
