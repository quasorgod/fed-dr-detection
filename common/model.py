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


def build_model(cfg) -> nn.Module:
    m = timm.create_model(
        cfg.model.name, pretrained=cfg.model.pretrained, num_classes=cfg.data.num_classes
    )
    m = bn_to_gn(m, cfg.model.get("max_groups", 32))
    for mod in m.modules():
        if hasattr(mod, "inplace"):
            mod.inplace = False
    return m


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
