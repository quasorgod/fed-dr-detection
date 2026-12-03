"""Hospital-side inference: preprocessing, image quality check, grading and Grad-CAM.

Runs on CPU. Uses the same Ben Graham preprocessing and MobileViT-S model as training.
"""
from __future__ import annotations

import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from common.config import load_config
from common.data import _crop_circle, ben_graham, build_transforms
from common.model import build_model
from common.utils import CLASS_NAMES

REFER_FROM = 2  # grade >= 2 (Moderate+) = referable DR


class Grader:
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

    @property
    def demo(self) -> bool:
        return self.checkpoint is None

    def _hook(self, _m, _i, out):
        self._acts = out
        if out.requires_grad:
            out.retain_grad()

    # ------------------------------------------------------------------ quality
    @staticmethod
    def quality(rgb: np.ndarray) -> list[dict]:
        """Cheap checks a screener would otherwise do by eye. Each item: ok/level/text."""
        checks = []
        h, w = rgb.shape[:2]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        mask = gray > 7
        fov = mask.mean()
        corners = np.concatenate([gray[:h // 10, :w // 10].ravel(), gray[-h // 10:, -w // 10:].ravel()])
        inside = rgb[mask] if mask.any() else rgb.reshape(-1, 3)
        r, g, b = inside.mean(0)
        is_fundus = corners.mean() < 40 and r > b * 1.2 and 0.25 < fov < 0.98
        checks.append({"name": "Looks like a fundus photo", "ok": bool(is_fundus),
                       "detail": "Dark border and red-orange retina found" if is_fundus else
                       "No circular retina on a dark background. Check the file is a fundus photo."})
        short = min(h, w)
        checks.append({"name": "Resolution", "ok": short >= 400,
                       "detail": f"{w} × {h} px" + ("" if short >= 400 else ". Low resolution can hide small lesions.")})
        lum = float(gray[mask].mean()) if mask.any() else 0.0
        exp_ok = 35 <= lum <= 200
        checks.append({"name": "Exposure", "ok": exp_ok,
                       "detail": "Even exposure" if exp_ok else
                       ("Image is too dark" if lum < 35 else "Image is overexposed")})
        crop = cv2.resize(cv2.cvtColor(_crop_circle(rgb), cv2.COLOR_RGB2GRAY), (512, 512))
        sharp = float(cv2.Laplacian(crop, cv2.CV_64F).var())
        sharp_ok = sharp >= 12
        checks.append({"name": "Focus", "ok": sharp_ok,
                       "detail": "Vessels are sharp" if sharp_ok else "Image looks blurred. Retake if possible."})
        return checks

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
        p = probs.detach().numpy()
        refer_p = float(p[REFER_FROM:].sum())
        return {
            "grade": k,
            "grade_name": CLASS_NAMES[k],
            "probs": [round(float(v), 4) for v in p],
            "confidence": round(float(p[k]), 4),
            "refer": refer_p >= 0.5,
            "refer_probability": round(refer_p, 4),
            "_pre": pre,
            "_cam": cam.numpy(),
        }

    # ------------------------------------------------------------------ images
    @staticmethod
    def display_image(rgb: np.ndarray, size: int = 512) -> np.ndarray:
        """Cropped, square, circular-masked colour fundus for the viewer."""
        crop = _crop_circle(rgb)
        hh, ww = crop.shape[:2]
        s = max(hh, ww)
        canvas = np.zeros((s, s, 3), np.uint8)
        canvas[(s - hh) // 2:(s - hh) // 2 + hh, (s - ww) // 2:(s - ww) // 2 + ww] = crop
        return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)

    @staticmethod
    def heatmap_overlay(display: np.ndarray, cam: np.ndarray) -> np.ndarray:
        s = display.shape[0]
        c = cv2.resize(cam.astype(np.float32), (s, s), interpolation=cv2.INTER_CUBIC)
        c = cv2.GaussianBlur(c, (0, 0), s / 40)
        c = np.clip(c / (c.max() + 1e-8), 0, 1)
        col = cv2.applyColorMap((c * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]
        alpha = (np.clip((c - 0.25) / 0.75, 0, 1) * 0.65)[..., None]
        base = (display * 0.85).astype(np.float32)
        out = base * (1 - alpha) + col.astype(np.float32) * alpha
        mask = display.max(2, keepdims=True) > 7
        return np.where(mask, out, display).astype(np.uint8)
