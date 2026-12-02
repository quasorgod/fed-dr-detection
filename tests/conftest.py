import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common.config import load_config  # noqa: E402
from common.data import APTOS_COUNTS  # noqa: E402


@pytest.fixture
def cfg(tmp_path):
    return load_config(os.path.join(ROOT, "configs", "smoke.yaml"), [
        f"output.results_dir={tmp_path}/results",
        f"output.checkpoint_dir={tmp_path}/ckpt",
        f"partition.out_dir={tmp_path}/parts",
    ])


@pytest.fixture
def aptos_labels():
    """Labels with the exact APTOS 2019 class counts (3,662 images)."""
    rng = np.random.default_rng(0)
    y = np.concatenate([np.full(n, c) for c, n in enumerate(APTOS_COUNTS)])
    rng.shuffle(y)
    return y.astype(np.int64)
