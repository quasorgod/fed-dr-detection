"""FR2 / NFR1 — Adaptive differential privacy.

AdaptivePrivacyConfig : the σ(t) = σ0·e^(−λt) schedule
GradientPrivacyManager: DP-SGD step = per-sample grads -> clip to C -> sum ->
                        + N(0, σ²C²) -> average, with Opacus RDP accounting.

Why not Opacus' GradSampleModule? MobileViT folds image patches into the batch
dimension inside its transformer blocks, so Opacus' per-layer hooks see the wrong
batch size and compute wrong per-sample grads. We instead compute exact per-sample
gradients over the *whole* model with torch.func.vmap, and keep Opacus for Poisson
sampling (DPDataLoader) and Rényi-DP accounting (RDPAccountant). The DP-SGD maths
is identical to Opacus' (Abadi et al. 2016).
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from opacus.accountants import RDPAccountant
from torch.func import functional_call, grad_and_value, vmap
from torch.nn.attention import SDPBackend, sdpa_kernel


@dataclass
class AdaptivePrivacyConfig:
    max_grad_norm: float = 1.0
    sigma0: float = 1.5
    lam: float = 0.07
    sigma_min: float | None = None
    delta: float = 1e-5
    eps_max: float = 10.0

    @classmethod
    def from_cfg(cls, dp):
        return cls(dp.max_grad_norm, dp.sigma0, dp.lam, dp.sigma_min, dp.delta, dp.eps_max)

    def sigma(self, t: int) -> float:
        s = self.sigma0 * math.exp(-self.lam * t)
        return max(s, self.sigma_min) if self.sigma_min is not None else s


class GradientPrivacyManager:
    def __init__(self, model: nn.Module, pcfg: AdaptivePrivacyConfig, microbatch: int = 16):
        self.model = model
        self.pcfg = pcfg
        self.microbatch = microbatch
        self.accountant = RDPAccountant()
        self._psg = None

    # -- per-sample gradients -------------------------------------------------
    def _build(self):
        model = self.model
        buffers = {k: v for k, v in model.named_buffers()}

        def loss_fn(params, x, y):
            out = functional_call(model, (params, buffers), (x.unsqueeze(0),))
            return F.cross_entropy(out, y.unsqueeze(0))

        self._psg = vmap(grad_and_value(loss_fn), in_dims=(None, 0, 0), randomness="different")

    def per_sample_grads(self, x, y):
        # DP safety: BatchNorm must never use batch statistics (that would mix samples)
        for mod in self.model.modules():
            if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                mod.eval()
        if self._psg is None:
            self._build()
        params = {k: p.detach() for k, p in self.model.named_parameters() if p.requires_grad}
        grads, losses = [], []
        # math attention kernel: vmap has batching rules for it (fused kernels fall
        # back to a slow per-sample loop)
        for i in range(0, len(x), self.microbatch):
            with sdpa_kernel(SDPBackend.MATH):
                g, l = self._psg(params, x[i: i + self.microbatch], y[i: i + self.microbatch])
            grads.append(g)
            losses.append(l)
        return {k: torch.cat([c[k] for c in grads]) for k in params}, torch.cat(losses)

    # -- DP-SGD ---------------------------------------------------------------
    @torch.no_grad()
    def privatize(self, psg: dict, sigma: float, expected_batch: float):
        """Clip each sample's full gradient to C, sum, add Gaussian noise, average.
        Writes .grad on the model params. Returns mean pre-clip grad norm."""
        C = self.pcfg.max_grad_norm
        names = list(psg)
        n = psg[names[0]].shape[0] if names else 0
        if n > 0:
            norms = torch.stack([psg[k].flatten(1).norm(dim=1) for k in names], 1).norm(dim=1)
            factor = (C / (norms + 1e-6)).clamp(max=1.0)
        params = dict(self.model.named_parameters())
        for k in names:
            p = params[k]
            summed = (torch.einsum("b,b...->...", factor, psg[k]) if n > 0
                      else torch.zeros_like(p))
            noise = torch.normal(0.0, sigma * C, size=p.shape, device=p.device)
            p.grad = (summed + noise) / expected_batch
        return float(norms.mean()) if n > 0 else 0.0

    def dp_step(self, x, y, optimizer, sigma: float, sample_rate: float, expected_batch: float):
        """One DP-SGD step on a Poisson-sampled batch (may be empty).
        Returns (mean pre-clip grad norm, mean loss or None)."""
        optimizer.zero_grad(set_to_none=True)
        if len(x) > 0:
            psg, losses = self.per_sample_grads(x, y)
            loss = float(losses.mean())
        else:
            psg = {k: p.new_zeros((0, *p.shape)) for k, p in self.model.named_parameters()
                   if p.requires_grad}
            loss = None
        gnorm = self.privatize(psg, sigma, expected_batch)
        optimizer.step()
        self.accountant.step(noise_multiplier=sigma, sample_rate=sample_rate)
        return gnorm, loss

    # -- accounting -----------------------------------------------------------
    def epsilon(self) -> float:
        if not self.accountant.history:
            return 0.0
        return float(self.accountant.get_epsilon(self.pcfg.delta))

    def projected_epsilon(self, sigma: float, sample_rate: float, steps: int) -> float:
        """ε we *would* have after `steps` more steps at `sigma` (used to stop
        before breaking ε_max instead of after)."""
        acc = copy.deepcopy(self.accountant)
        acc.history.append((sigma, sample_rate, steps))
        return float(acc.get_epsilon(self.pcfg.delta))
