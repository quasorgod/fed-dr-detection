"""Exercises the real APTOS loading path (CSV + PNG folders + cache) with fake images."""
import copy
import os

import cv2
import numpy as np
import pandas as pd

from common.config import _to_cfg, set_dotted
from common.data import apply_profile, ben_graham, load_public_bank, load_train_bank


def _fake_aptos(root, n_train=12, n_test=6):
    rng = np.random.default_rng(0)
    for split, n in (("train", n_train), ("test", n_test)):
        os.makedirs(root / f"{split}_images")
        ids = [f"{split}{i:03d}" for i in range(n)]
        for i in ids:
            img = np.zeros((300, 400, 3), np.uint8)
            cv2.circle(img, (200, 150), 130, tuple(int(v) for v in rng.integers(50, 255, 3)), -1)
            cv2.imwrite(str(root / f"{split}_images" / f"{i}.png"), img)
        df = pd.DataFrame({"id_code": ids})
        if split == "train":
            df["diagnosis"] = rng.integers(0, 5, n)
        df.to_csv(root / f"{split}.csv", index=False)


def test_real_loading_path_and_cache_reload(cfg, tmp_path):
    _fake_aptos(tmp_path / "aptos")
    d = copy.deepcopy(dict(cfg))
    for k, v in {"data.synthetic": False, "data.root": str(tmp_path / "aptos"),
                 "data.cache_dir": str(tmp_path / "cache"), "data.public_size": 4}.items():
        set_dotted(d, k, v)
    c = _to_cfg(d)
    a = load_train_bank(c)          # builds cache
    b = load_train_bank(c)          # reloads cache (this failed on Kaggle before)
    assert a.images.shape == (12, 64, 64, 3) and np.array_equal(a.images, b.images)
    assert list(a.ids) == list(b.ids) and b.ids.dtype.kind == "U"
    p1, p2 = load_public_bank(c), load_public_bank(c)
    assert p1.labels is None and len(p2.ids) == 4


def test_ben_graham_and_profiles_shapes(cfg):
    img = np.random.default_rng(0).integers(0, 255, (300, 400, 3), dtype=np.uint8)
    out = ben_graham(img, 64)
    assert out.shape == (64, 64, 3) and out.dtype == np.uint8
    for prof in ("clean", "blur_lowres", "color_shift"):
        h = cfg.heterogeneity
        h2 = copy.deepcopy(dict(h)); h2["lowres_size"] = 32
        assert apply_profile(out, prof, _to_cfg(h2)).shape == out.shape
