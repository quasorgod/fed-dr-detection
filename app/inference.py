"""Hospital-side inference: preprocessing, image quality check, grading and Grad-CAM.

Runs on CPU. Uses the same Ben Graham preprocessing and MobileViT-S model as training.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from common.config import load_config
from app.imaging import REFER_FROM, BaseGrader  # noqa: F401  (REFER_FROM re-exported)
from common.data import ben_graham, build_transforms
from common.model import build_model


class Grader(BaseGrader):
    def __init__(self, checkpoint: str | None, config: str = "configs/default.yaml"):
        cfg = load_config(config, ["model.pretrained=false", "model.init_checkpoint=null",
                                   "dp.enabled=false"])
        self.size = cfg.data.img_size
        self.model = build_model(cfg).eval()
        self.checkpoint = checkpoint if checkpoint and os.path.exists(checkpoint) else None
        if self.checkpoint:
            sd = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
            self.model.load_state_dict(sd)
        self.tf = build_transforms(train=False)
        self._acts = None
        self.model.final_conv.register_forward_hook(self._hook)

    def _hook(self, _m, _i, out):
        self._acts = out
        if out.requires_grad:
            out.retain_grad()

    # ------------------------------------------------------------------ grading
    def grade(self, rgb: np.ndarray) -> dict:
        pre = ben_graham(rgb, self.size)
        x = self.tf(pre).unsqueeze(0).requires_grad_(False)
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)  # makes activations require grad for CAM
            logits = self.model(x)
            probs = F.softmax(logits, 1)[0]
            k = int(probs.argmax())
            logits[0, k].backward()
        acts, grads = self._acts.detach()[0], self._acts.grad.detach()[0]
        cam = F.relu((grads.mean((1, 2), keepdim=True) * acts).sum(0))
        cam = cam / (cam.max() + 1e-8)
        return self.pack(probs.detach().numpy(), cam.numpy(), pre)
