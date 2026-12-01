"""Agents and decision rules.

Every agent exposes ``reset()`` and ``act(obs) -> (action, aux)``.  ``aux``
carries the uncertainty signals (when available) and an ``intervened`` flag so
that the evaluation can log them uniformly.

Rule family used in the experiments
    ens_mean      ensemble average, no uncertainty use (pass-through)
    ens_tiered    epistemic MI -> {follow, no-accelerate, brake}
    ens_pess      argmax of mean p(a) - lambda * std_i p_i(a)
    single_tiered the same tiers driven by a single policy's own entropy
    shield(x)     constant-velocity TTC override computed from OBSERVED vehicles
    always_slow / cruise  fixed policies (anchors for the safety/speed trade-off)
"""
from __future__ import annotations

import numpy as np

from ..envs.uadrive_env import FASTER, IDLE, SLOWER, observed_min_ttc
from .ensemble import Ensemble, NumpyActorCritic
from .uncertainty import entropy, signals


class Agent:
    name = "agent"

    def reset(self):
        pass

    def act(self, obs):
        raise NotImplementedError


class EnsembleMean(Agent):
    def __init__(self, ens: Ensemble, name="ens_mean"):
        self.ens, self.name = ens, name

    def act(self, obs):
        P, V = self.ens.forward(obs)
        aux = signals(P, V)
        a = int(np.argmax(P.mean(0)))
        aux.update(base_action=a, intervened=0)
        return a, aux


class EnsemblePessimistic(EnsembleMean):
    def __init__(self, ens, lam: float, name=None):
        super().__init__(ens, name or f"ens_pess_{lam:g}")
        self.lam = lam

    def act(self, obs):
        P, V = self.ens.forward(obs)
        aux = signals(P, V)
        base = int(np.argmax(P.mean(0)))
        a = int(np.argmax(P.mean(0) - self.lam * P.std(0)))
        aux.update(base_action=base, intervened=int(a != base))
        return a, aux


class Single(Agent):
    """One network on its own (member ``idx`` of a bank, or a standalone model)."""

    def __init__(self, net: NumpyActorCritic, name="single"):
        self.net, self.name = net, name

    def act(self, obs):
        p, v = self.net.forward(obs)
        a = int(np.argmax(p[0]))
        return a, dict(ent_single=float(entropy(p[0])), value=float(v[0]), base_action=a, intervened=0)


class Tiered(Agent):
    """Map an uncertainty signal to behaviour.

    u <  tau_mod : follow the base policy
    u <  tau_high: never accelerate (FASTER -> IDLE)
    u >= tau_high: brake (SLOWER)
    """

    def __init__(self, base: Agent, key: str, tau_mod: float, tau_high: float, name=None):
        self.base, self.key, self.t1, self.t2 = base, key, tau_mod, tau_high
        self.name = name or f"{base.name}+tier[{key}]"

    def reset(self):
        self.base.reset()

    def act(self, obs):
        a0, aux = self.base.act(obs)
        u = aux[self.key]
        a = a0
        if u >= self.t2:
            a = SLOWER
        elif u >= self.t1 and a0 == FASTER:
            a = IDLE
        aux = dict(aux, intervened=int(a != a0 or aux.get("intervened", 0)), tier=int(u >= self.t1) + int(u >= self.t2))
        return a, aux


class Shield(Agent):
    """Override with SLOWER when the *observed* vehicles imply TTC < tau."""

    def __init__(self, base: Agent, tau: float, name=None):
        self.base, self.tau = base, tau
        self.name = name or f"{base.name}+shield{tau:g}"

    def reset(self):
        self.base.reset()

    def act(self, obs):
        a0, aux = self.base.act(obs)
        if observed_min_ttc(obs) < self.tau and a0 != SLOWER:
            return SLOWER, dict(aux, intervened=1, shield=1)
        return a0, dict(aux, shield=0)


class Fixed(Agent):
    def __init__(self, action: int, name: str):
        self.action, self.name = action, name

    def act(self, obs):
        return self.action, dict(intervened=0)


class LSTMAgent(Agent):
    """Recurrent PPO baseline (torch/sb3-contrib needed)."""

    def __init__(self, model, name="ppo_lstm"):
        self.model, self.name = model, name
        self.reset()

    def reset(self):
        self.state, self.start = None, np.array([True])

    def act(self, obs):
        a, self.state = self.model.predict(np.asarray(obs, dtype=np.float32)[None], state=self.state, episode_start=self.start, deterministic=True)
        self.start = np.array([False])
        return int(a[0]), dict(intervened=0)


def always_slow():
    return Fixed(SLOWER, "always_slow")


def cruise():
    return Fixed(IDLE, "cruise")


class EpsilonRandom(Agent):
    """Behaviour policy for data collection: random action with probability eps."""

    def __init__(self, base: Agent, eps: float, seed: int = 0):
        self.base, self.eps, self.rng = base, eps, np.random.default_rng(seed)
        self.name = f"{base.name}+eps{eps:g}"

    def reset(self):
        self.base.reset()

    def act(self, obs):
        a, aux = self.base.act(obs)
        if self.rng.random() < self.eps:
            a = int(self.rng.integers(5))
        return a, aux


class RiskShield(Agent):
    """Override with SLOWER when a learned risk score exceeds a threshold.

    score = risk_mean            (mode "mean")
          = risk_mean + risk_std (mode "ucb": pessimistic about the risk estimate)
    """

    def __init__(self, base: Agent, risk, thr: float, mode: str = "mean", name=None):
        self.base, self.risk, self.thr, self.mode = base, risk, thr, mode
        self.name = name or f"{base.name}+risk[{mode}]"
        self.reset()

    def reset(self):
        self.base.reset()
        self.prev = [np.zeros(35), np.zeros(35)]

    def act(self, obs):
        a0, aux = self.base.act(obs)
        x = np.asarray(obs, dtype=float)
        feats = np.concatenate([x] + self.prev) if self.risk.hist else x
        self.prev = [x, self.prev[0]]
        m, s = self.risk.predict(feats[None])
        score = float(m[0] + (s[0] if self.mode == "ucb" else 0.0))
        aux = dict(aux, risk_mean=float(m[0]), risk_std=float(s[0]), risk_score=score)
        if score >= self.thr and a0 != SLOWER:
            return SLOWER, dict(aux, intervened=1)
        return a0, aux
