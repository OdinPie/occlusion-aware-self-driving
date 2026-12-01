"""Uncertainty signals computed from an ensemble's action distributions.

For member distributions p_i(a | s), i = 1..N, with mean p̄:

    total entropy      H[p̄]
    aleatoric          mean_i H[p_i]
    epistemic (MI)     H[p̄] - mean_i H[p_i]   (= generalised Jensen-Shannon divergence)

Note that the JSD over members *is* the mutual-information term, so they are one
signal, not two.  ``action_var`` (variance of probabilities across members) and
``value_var`` (variance of the critics) are reported as separate signals.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12


def entropy(p: np.ndarray, axis: int = -1) -> np.ndarray:
    p = np.clip(p, EPS, 1.0)
    return -(p * np.log(p)).sum(axis=axis)


def decompose(P: np.ndarray) -> dict:
    """P: (N_members, N_actions)."""
    pbar = P.mean(axis=0)
    total = float(entropy(pbar))
    aleatoric = float(entropy(P, axis=-1).mean())
    return dict(
        total_entropy=total,
        aleatoric=aleatoric,
        mi=max(total - aleatoric, 0.0),
        action_var=float(P.var(axis=0).mean()),
    )


def signals(P: np.ndarray, V: np.ndarray | None = None) -> dict:
    out = decompose(P)
    out["ent_single"] = float(entropy(P[0]))  # first member alone: the "no ensemble" baseline
    if V is not None:
        out["value_var"] = float(np.var(V))
    return out


SIGNAL_NAMES = ["mi", "aleatoric", "total_entropy", "action_var", "value_var", "ent_single"]
