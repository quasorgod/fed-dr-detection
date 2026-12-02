"""Data layer: APTOS loading, Ben Graham preprocessing + cache, per-node
degradation profiles (feature skew), and torch Datasets.

Pipeline (report Section 4.4):
  raw fundus -> circle crop -> resize 224 -> Ben Graham illumination correction
  -> [fixed per-node degradation profile] -> augmentation -> ImageNet normalize
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# APTOS 2019 global class distribution (counts) — used for synthetic data only
APTOS_COUNTS = [1805, 370, 999, 193, 295]


# ---------------------------------------------------------------- preprocessing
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


def _load_one(args):
    path, size = args
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return ben_graham(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), size)


def preprocess_folder(paths: list[str], size: int, workers: int = 4) -> np.ndarray:
    with Pool(max(1, workers)) as p:
        imgs = p.map(_load_one, [(pth, size) for pth in paths], chunksize=16)
    return np.stack(imgs)


# ---------------------------------------------------------------- datasets on disk
@dataclass
class ImageBank:
    """All images of one split, preprocessed, uint8 [N,H,W,3]."""
    ids: np.ndarray
    images: np.ndarray
    labels: np.ndarray | None  # None for the unlabeled public set


def _synthetic_bank(n: int, size: int, seed: int, labeled=True) -> ImageBank:
    """Random 'fundus-like' discs whose colour/spots depend on the class, so a
    model can actually learn something in smoke tests."""
    rng = np.random.default_rng(seed)
    p = np.array(APTOS_COUNTS) / sum(APTOS_COUNTS)
    labels = rng.choice(5, size=n, p=p)
    imgs = np.full((n, size, size, 3), 128, np.uint8)
    yy, xx = np.mgrid[:size, :size]
    disc = (yy - size / 2) ** 2 + (xx - size / 2) ** 2 < (0.45 * size) ** 2
    for i, c in enumerate(labels):
        base = rng.normal(128, 10, (size, size, 3))
        base[..., 0] += 15 * c
        for _ in range(int(3 * c)):  # "lesions"
            cy, cx = rng.integers(size // 4, 3 * size // 4, 2)
            base[(yy - cy) ** 2 + (xx - cx) ** 2 < (size / 20) ** 2] = [200, 40, 40]
        imgs[i][disc] = np.clip(base, 0, 255).astype(np.uint8)[disc]
    ids = np.array([f"syn{seed}_{i:05d}" for i in range(n)])
    return ImageBank(ids, imgs, labels.astype(np.int64) if labeled else None)


def resolve_root(root: str) -> str:
    """'auto' (or a missing path) -> find the folder holding APTOS train.csv."""
    if root and root != "auto" and os.path.exists(os.path.join(root, "train.csv")):
        return root
    import glob
    hits = [h for h in glob.glob("/kaggle/input/**/train.csv", recursive=True)
            if os.path.isdir(os.path.join(os.path.dirname(h), "train_images"))]
    if not hits:
        raise FileNotFoundError(f"APTOS data not found (data.root={root})")
    return os.path.dirname(hits[0])


def load_train_bank(cfg) -> ImageBank:
    d = cfg.data
    if d.synthetic:
        return _synthetic_bank(d.synthetic_n, d.img_size, cfg.seed)
    os.makedirs(d.cache_dir, exist_ok=True)
    cache = os.path.join(d.cache_dir, f"train_{d.img_size}.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)  # our own cache file
        return ImageBank(z["ids"].astype(str), z["images"], z["labels"])
    root = resolve_root(d.root)
    df = pd.read_csv(os.path.join(root, "train.csv"))
    paths = [os.path.join(root, "train_images", f"{i}.png") for i in df.id_code]
    imgs = preprocess_folder(paths, d.img_size, os.cpu_count() or 4)
    bank = ImageBank(df.id_code.values.astype(str), imgs, df.diagnosis.values.astype(np.int64))
    np.savez(cache, ids=bank.ids, images=bank.images, labels=bank.labels)
    return bank


def load_public_bank(cfg, train_bank: ImageBank | None = None) -> ImageBank:
    """Unlabeled shared public batch for FedKD (labels are never used)."""
    d = cfg.data
    if d.synthetic:
        return _synthetic_bank(d.public_size, d.img_size, cfg.seed + 1, labeled=False)
    if d.public_source == "aptos_test":
        cache = os.path.join(d.cache_dir, f"public_{d.img_size}_{d.public_size}.npz")
        if os.path.exists(cache):
            z = np.load(cache, allow_pickle=True)
            return ImageBank(z["ids"].astype(str), z["images"], None)
        root = resolve_root(d.root)
        df = pd.read_csv(os.path.join(root, "test.csv"))
        ids = df.id_code.sample(n=min(d.public_size, len(df)), random_state=cfg.seed).values.astype(str)
        paths = [os.path.join(root, "test_images", f"{i}.png") for i in ids]
        imgs = preprocess_folder(paths, d.img_size, os.cpu_count() or 4)
        np.savez(cache, ids=ids, images=imgs)
        return ImageBank(ids, imgs, None)
    raise ValueError(
        "public_source=carve_from_train changes FR1's image counts — "
        "handled in partitioning.dirichlet.carve_public (discuss before using)."
    )


# ---------------------------------------------------------------- feature skew
def apply_profile(img: np.ndarray, profile: str, h) -> np.ndarray:
    """Deterministic per-node 'camera signature' (report Section 2 / 4.4)."""
    if profile == "clean":
        return img
    if profile == "blur_lowres":  # older camera
        s = img.shape[0]
        out = cv2.GaussianBlur(img, (0, 0), h.blur_sigma)
        out = cv2.resize(out, (h.lowres_size, h.lowres_size), interpolation=cv2.INTER_AREA)
        return cv2.resize(out, (s, s), interpolation=cv2.INTER_LINEAR)
    if profile == "color_shift":  # differently calibrated sensor
        f = img.astype(np.float32)
        f = f * h.brightness
        f = (f - f.mean()) * h.contrast + f.mean()
        hsv = cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * h.saturation, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    raise ValueError(f"unknown profile {profile}")


def apply_profile_batch(imgs: np.ndarray, profile: str, h) -> np.ndarray:
    if profile == "clean" or len(imgs) == 0:
        return imgs
    return np.stack([apply_profile(im, profile, h) for im in imgs])


# ---------------------------------------------------------------- torch datasets
def build_transforms(train: bool, augment: bool = True):
    tf = [T.ToImage()]
    if train and augment:
        tf += [
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(20),
            T.ColorJitter(0.1, 0.1, 0.1),
        ]
    tf += [T.ToDtype(torch.float32, scale=True), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return T.Compose(tf)


class ArrayDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray | None, transform):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        x = self.transform(self.images[i])
        if self.labels is None:
            return x, i  # index lets the server align distillation targets
        return x, int(self.labels[i])


def denormalize(x: torch.Tensor) -> torch.Tensor:
    m = torch.tensor(IMAGENET_MEAN, device=x.device).view(-1, 1, 1)
    s = torch.tensor(IMAGENET_STD, device=x.device).view(-1, 1, 1)
    return (x * s + m).clamp(0, 1)


# ---------------------------------------------------------------- public pretraining data
def find_pretrain_files(root: str = "auto"):
    """EyePACS 2015 (Kaggle 'diabetic-retinopathy-2015-data-colored-resized', CC0):
    trainLabels.csv (image, level) + images somewhere below root. Returns (paths, labels)."""
    import glob
    if root == "auto":
        hits = glob.glob("/kaggle/input/**/trainLabels.csv", recursive=True)
        if not hits:
            raise FileNotFoundError("EyePACS trainLabels.csv not found under /kaggle/input")
        csv = hits[0]
        root = os.path.dirname(csv)
    else:
        csv = os.path.join(root, "trainLabels.csv")
    df = pd.read_csv(csv)
    files = {}
    for ext in ("png", "jpeg", "jpg"):
        for f in glob.glob(os.path.join(root, "**", f"*.{ext}"), recursive=True):
            files[os.path.splitext(os.path.basename(f))[0]] = f
    df = df[df.image.isin(files)]
    return np.array([files[i] for i in df.image]), df.level.values.astype(np.int64)


class StreamingFundusDataset(Dataset):
    """Reads + Ben-Graham-preprocesses each image on the fly (no giant RAM cache)."""

    def __init__(self, paths, labels, size: int, transform):
        self.paths, self.labels, self.size, self.transform = paths, labels, size, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(_load_one((self.paths[i], self.size))), int(self.labels[i])
