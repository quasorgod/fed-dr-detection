"""YAML config loading with `_base_` inheritance and dotted CLI overrides."""
from __future__ import annotations

import copy
import os
from typing import Any

import yaml


class Cfg(dict):
    """dict with attribute access (cfg.train.lr)."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Cfg(v) if isinstance(v, dict) and not isinstance(v, Cfg) else v

    def __setattr__(self, k, v):
        self[k] = v


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _to_cfg(d):
    if isinstance(d, dict):
        return Cfg({k: _to_cfg(v) for k, v in d.items()})
    return d


def load_config(path: str, overrides: list[str] | None = None) -> Cfg:
    with open(path) as f:
        d = yaml.safe_load(f) or {}
    base = d.pop("_base_", None)
    if base:
        d = _merge(load_config(os.path.join(os.path.dirname(path), base)), d)
    for ov in overrides or []:
        key, _, val = ov.partition("=")
        set_dotted(d, key.strip(), _parse_value(val))
    return _to_cfg(d)


def _parse_value(val: str):
    """YAML-parse a CLI value; also accept 3e-4 style floats (YAML 1.1 reads them as str)."""
    v = yaml.safe_load(val)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            pass
    return v


def set_dotted(d: dict, key: str, val: Any):
    parts = key.split(".")
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = val


def dump_config(cfg: dict, path: str):
    def plain(x):
        return {k: plain(v) for k, v in x.items()} if isinstance(x, dict) else x

    with open(path, "w") as f:
        yaml.safe_dump(plain(cfg), f, sort_keys=False)
