"""Torch-free preprocessing shared by training and the screening app."""
from __future__ import annotations

import cv2
import numpy as np

CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _crop_circle(img: np.ndarray, tol: int = 7) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if not mask.any():
        return img
    rows, cols = np.where(mask.any(1))[0], np.where(mask.any(0))[0]
    return img[rows[0]: rows[-1] + 1, cols[0]: cols[-1] + 1]


def ben_graham(img: np.ndarray, size: int) -> np.ndarray:
    """Ben Graham (Kaggle DR 2015) local-average colour subtraction."""
    img = _crop_circle(img)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    img = cv2.addWeighted(img, 4, cv2.GaussianBlur(img, (0, 0), size / 30), -4, 128)
    mask = np.zeros((size, size), np.uint8)
    cv2.circle(mask, (size // 2, size // 2), int(size * 0.47), 1, -1)
    img = img * mask[..., None] + 128 * (1 - mask[..., None])
    return img.astype(np.uint8)


def to_input(img: np.ndarray) -> np.ndarray:
    """uint8 HWC RGB -> normalised float32 NCHW (same as the eval transform)."""
    x = img.astype(np.float32) / 255.0
    x = (x - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    return x.transpose(2, 0, 1)[None]
