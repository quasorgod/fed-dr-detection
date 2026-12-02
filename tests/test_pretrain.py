"""Public-pretraining path on a fake EyePACS folder (same layout as the Kaggle copy)."""
import copy
import os

import cv2
import numpy as np
import pandas as pd
import torch

from common.config import _to_cfg, set_dotted
from common.data import find_pretrain_files
from common.model import build_model
from orchestrator.pretrain import run_pretrain
from orchestrator.setup import Experiment

NAMES = ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]


def _fake_eyepacs(root, n=40):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        lvl = int(i % 5)
        d = root / "colored_images" / NAMES[lvl]
        d.mkdir(parents=True, exist_ok=True)
        img = np.zeros((224, 224, 3), np.uint8)
        cv2.circle(img, (112, 112), 100, tuple(int(v) for v in rng.integers(40, 255, 3)), -1)
        cv2.imwrite(str(d / f"{i}_left.png"), img)
        rows.append((f"{i}_left", lvl))
    pd.DataFrame(rows, columns=["image", "level"]).to_csv(root / "trainLabels.csv", index=False)


def _with(cfg, **kv):
    d = copy.deepcopy(dict(cfg))
    for k, v in kv.items():
        set_dotted(d, k, v)
    return _to_cfg(d)


def test_find_files_and_pretrain_then_init(cfg, tmp_path):
    _fake_eyepacs(tmp_path / "eyepacs")
    p, y = find_pretrain_files(str(tmp_path / "eyepacs"))
    assert len(p) == 40 and np.bincount(y).tolist() == [8] * 5
    ck = str(tmp_path / "pre.pt")
    c = _with(cfg, **{"pretrain.root": str(tmp_path / "eyepacs"), "pretrain.epochs": 1,
                      "pretrain.batch_size": 8, "pretrain.holdout": 0.25, "pretrain.out": ck})
    s = run_pretrain(Experiment(c, "pre"))
    assert os.path.exists(ck) and "eyepacs_holdout" in s
    m = build_model(_with(cfg, **{"model.init_checkpoint": ck}))
    saved = torch.load(ck)
    assert all(torch.equal(v, saved[k]) for k, v in m.state_dict().items())
    bn = [x for x in m.modules() if isinstance(x, torch.nn.modules.batchnorm._BatchNorm)]
    assert all(x.momentum == 0.0 for x in bn)   # frozen again downstream
