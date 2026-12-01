"""YAML config loading and the standard directory layout."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


class Cfg(dict):
    """dict with attribute access (read-only convenience)."""

    def __getattr__(self, k):
        v = self[k]
        return Cfg(v) if isinstance(v, dict) else v


def load_config(path: str | Path) -> Cfg:
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = ROOT / p
    with open(p) as f:
        return Cfg(yaml.safe_load(f))


def models_dir(cfg) -> Path:
    return ROOT / "models" / cfg["name"]


def results_dir(cfg, *sub) -> Path:
    d = ROOT / "results" / cfg["name"]
    for s in sub:
        d = d / s
    d.mkdir(parents=True, exist_ok=True)
    return d
