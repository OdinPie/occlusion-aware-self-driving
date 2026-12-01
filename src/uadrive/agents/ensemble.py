"""Numpy inference for SB3 PPO actor-critic MLPs (no torch needed at run time)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def export_numpy(model, path) -> None:
    sd = {k: v.detach().cpu().numpy() for k, v in model.policy.state_dict().items()}
    np.savez(path, **sd)


def _softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class NumpyActorCritic:
    def __init__(self, params: dict):
        g = lambda k: np.asarray(params[k], dtype=np.float64)
        self.pi = [(g(f"mlp_extractor.policy_net.{i}.weight"), g(f"mlp_extractor.policy_net.{i}.bias")) for i in (0, 2)]
        self.vf = [(g(f"mlp_extractor.value_net.{i}.weight"), g(f"mlp_extractor.value_net.{i}.bias")) for i in (0, 2)]
        self.a_w, self.a_b = g("action_net.weight"), g("action_net.bias")
        self.v_w, self.v_b = g("value_net.weight"), g("value_net.bias")

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            return cls({k: z[k] for k in z.files})

    def forward(self, obs):
        x = np.atleast_2d(np.asarray(obs, dtype=np.float64))
        h = x
        for w, b in self.pi:
            h = np.tanh(h @ w.T + b)
        probs = _softmax(h @ self.a_w.T + self.a_b)
        h = x
        for w, b in self.vf:
            h = np.tanh(h @ w.T + b)
        value = (h @ self.v_w.T + self.v_b)[:, 0]
        return probs, value


class Ensemble:
    """A set of independently trained members evaluated together."""

    def __init__(self, members: list[NumpyActorCritic]):
        self.members = members

    def __len__(self):
        return len(self.members)

    def forward(self, obs):
        outs = [m.forward(obs) for m in self.members]
        P = np.stack([o[0][0] for o in outs])  # (N, A)
        V = np.array([o[1][0] for o in outs])  # (N,)
        return P, V


def member_paths(models_dir: Path, e: int) -> list[Path]:
    return sorted((Path(models_dir) / f"ens{e}").glob("m*.npz"))


def load_ensemble(models_dir: Path, e: int, n_members: int | None = None) -> Ensemble:
    paths = member_paths(models_dir, e)[: n_members]
    if not paths:
        raise FileNotFoundError(f"no members for ensemble {e} in {models_dir}")
    return Ensemble([NumpyActorCritic.load(p) for p in paths])


def list_ensembles(models_dir: Path) -> list[int]:
    return sorted(int(p.name[3:]) for p in Path(models_dir).glob("ens*") if p.is_dir())
