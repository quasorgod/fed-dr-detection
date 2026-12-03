"""Lightweight grader on onnxruntime: same preprocessing, outputs and heatmap as `Grader`, no PyTorch.

Grad-CAM in closed form: features -> global average pool -> linear, so d logit_k / d A = W_k / (H*W)
and CAM_k = relu(sum_c W_kc * A_c) up to a positive scale, which the max-normalisation removes.
"""
from __future__ import annotations

import os

import numpy as np
import onnxruntime as ort

from app.imaging import BaseGrader
from common.preprocess import ben_graham, to_input

IMG_SIZE = 224


class OnnxGrader(BaseGrader):
    def __init__(self, onnx_path: str, threads: int = 2):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
        self.fc = np.load(onnx_path.replace(".onnx", "_fc.npy"))
        self.checkpoint = onnx_path if os.path.exists(onnx_path) else None
        self.size = IMG_SIZE

    def grade(self, rgb: np.ndarray) -> dict:
        pre = ben_graham(rgb, self.size)
        logits, feats = self.sess.run(None, {"image": to_input(pre)})
        z = logits[0] - logits[0].max()
        p = np.exp(z) / np.exp(z).sum()
        k = int(p.argmax())
        cam = np.maximum(np.tensordot(self.fc[k], feats[0], axes=1), 0)
        cam = cam / (cam.max() + 1e-8)
        return self.pack(p, cam.astype(np.float32), pre)
