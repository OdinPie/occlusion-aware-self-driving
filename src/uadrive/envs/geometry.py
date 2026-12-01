"""Constant-velocity time-to-conflict, shared by the shield, labels and metrics."""
from __future__ import annotations

import numpy as np

HORIZON = 10.0  # seconds; "no conflict" is reported as HORIZON


def _interval(d, v, h):
    """Times t at which |d + v t| < h."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-h - d) / v
        t2 = (h - d) / v
    lo, hi = np.minimum(t1, t2), np.maximum(t1, t2)
    static = np.abs(v) < 1e-6
    inside = np.abs(d) < h
    lo = np.where(static, np.where(inside, -np.inf, np.inf), lo)
    hi = np.where(static, np.where(inside, np.inf, -np.inf), hi)
    return lo, hi


def ttc_cv(dx, dy, dvx, dvy, half_len: float = 5.0, half_wid: float = 2.0) -> np.ndarray:
    """Earliest time of a bounding-box conflict under constant relative velocity.

    Arguments are the position / velocity of the *other* vehicle relative to the
    ego (any shape).  Returns ``HORIZON`` where no conflict occurs within it.
    """
    dx, dy, dvx, dvy = (np.atleast_1d(np.asarray(a, dtype=float)) for a in (dx, dy, dvx, dvy))
    lx, hx = _interval(dx, dvx, half_len)
    ly, hy = _interval(dy, dvy, half_wid)
    lo = np.maximum(np.maximum(lx, ly), 0.0)
    hi = np.minimum(hx, hy)
    t = np.where(lo <= hi, lo, np.inf)
    return np.minimum(t, HORIZON)


def min_ttc(dx, dy, dvx, dvy, mask=None) -> float:
    t = ttc_cv(dx, dy, dvx, dvy)
    if mask is not None:
        t = t[np.asarray(mask, dtype=bool)]
    return float(t.min()) if t.size else HORIZON
