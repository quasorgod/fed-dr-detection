from __future__ import annotations

import io
import json
import os
import random
import time

import numpy as np
import torch

CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def save_json(obj, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def load_json(path: str):
    with open(path) as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.tolist()
    raise TypeError(type(o))


def serialized_nbytes(obj) -> int:
    """Bytes on the wire if this object were sent with torch.save."""
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getbuffer().nbytes


def raw_nbytes(obj) -> int:
    """Raw payload size: tensor bytes + 8 B per int/float + utf-8 strings."""
    if obj is None:
        return 0
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, np.ndarray):
        return obj.nbytes
    if isinstance(obj, dict):
        return sum(raw_nbytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(raw_nbytes(v) for v in obj)
    if isinstance(obj, str):
        return len(obj.encode())
    return 8


def autocast(device, enabled: bool):
    """fp16 autocast on CUDA (T4 tensor cores). Never used inside DP-SGD steps."""
    return torch.autocast("cuda", dtype=torch.float16, enabled=bool(enabled) and device.type == "cuda")


def make_scaler(device, enabled: bool):
    return torch.amp.GradScaler("cuda", enabled=bool(enabled) and device.type == "cuda")


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.elapsed = time.time() - self.t0
