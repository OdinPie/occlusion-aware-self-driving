"""Belief-based braking: reason about vehicles that are currently hidden.

The observation has no vehicle identities and a hidden vehicle is simply absent.
This agent therefore keeps a small tracker (agent-side only, using the
observation and nothing else):

* every visible vehicle becomes a track (relative position + absolute velocity);
* a track that stops being seen keeps moving under constant velocity and its
  belief of still existing decays with the time since it was last seen;
* the fraction of established tracks that are missing at any moment estimates the
  agent's *own* occlusion level online (``p_hat``).

Two uncertainty-driven behaviours follow:

1. belief-weighted time-to-collision: a lost track triggers braking if its
   extrapolated TTC is below ``tau_lost * existence_belief``;
2. in the merge-approach zone the speed cap falls as the estimated occlusion
   level rises (``cap = 30 - cap_slope * p_hat``): more hidden, more cautious.
"""
from __future__ import annotations

import numpy as np

from ..envs.geometry import ttc_cv
from ..envs.uadrive_env import SLOWER, decode_obs
from .rules import Agent


class BeliefTracker:
    def __init__(self, max_age=8, gate_x=12.0, gate_x_per_age=4.0, gate_y=3.5, ema=0.8, sensor_range=150.0):
        self.max_age, self.gx, self.gxa, self.gy, self.ema, self.rng = max_age, gate_x, gate_x_per_age, gate_y, ema, sensor_range
        self.reset()

    def reset(self):
        self.tracks, self.p_hat, self.prev_speed = [], 0.0, None

    def update(self, d: dict) -> None:
        v = d["ego_speed"]
        vavg = 0.5 * (v + (self.prev_speed if self.prev_speed is not None else v))
        self.prev_speed = v
        for t in self.tracks:  # dead-reckon every track one step (1 s)
            t["dx"] += t["vx"] - vavg
            t["dy"] += t["vy"]
            t["age"] += 1
        self.tracks = [t for t in self.tracks if t["age"] <= self.max_age and abs(t["dx"]) <= self.rng]
        meas = [(d["dx"][i], d["dy"][i], d["dvx"][i] + v, d["dvy"][i]) for i in range(len(d["present"])) if d["present"][i]]
        used, n_old = set(), len(self.tracks)
        for t in sorted(self.tracks, key=lambda t: t["age"]):
            best, bd = None, 1e9
            for j, m in enumerate(meas):
                if j in used:
                    continue
                gx = self.gx + self.gxa * max(t["age"] - 1, 0)
                if abs(m[0] - t["dx"]) < gx and abs(m[1] - t["dy"]) < self.gy:
                    dd = np.hypot(m[0] - t["dx"], 3.0 * (m[1] - t["dy"]))
                    if dd < bd:
                        bd, best = dd, j
            if best is not None:
                used.add(best)
                m = meas[best]
                t.update(dx=m[0], dy=m[1], vx=m[2], vy=m[3], age=0)
        lost = sum(1 for t in self.tracks if t["age"] > 0)
        if n_old:
            self.p_hat = self.ema * self.p_hat + (1 - self.ema) * lost / n_old
        for j, m in enumerate(meas):
            if j not in used:
                self.tracks.append(dict(dx=m[0], dy=m[1], vx=m[2], vy=m[3], age=0))


class BeliefShield(Agent):
    def __init__(self, base: Agent, tau_vis=5.0, tau_lost=4.0, decay=4.0, cap_slope=20.0, zone=(150.0, 320.0), min_cap=12.0, q_min=0.2, name=None):
        self.base, self.tau_vis, self.tau_lost, self.decay = base, tau_vis, tau_lost, decay
        self.cap_slope, self.zone, self.min_cap, self.q_min = cap_slope, zone, min_cap, q_min
        self.tr = BeliefTracker()
        self.name = name or f"{base.name}+belief"

    def reset(self):
        self.base.reset()
        self.tr.reset()

    def act(self, obs):
        a0, aux = self.base.act(obs)
        d = decode_obs(obs)
        self.tr.update(d)
        v, tracks = d["ego_speed"], self.tr.tracks
        brake_ttc = False
        if tracks:
            dx = np.array([t["dx"] for t in tracks])
            ttc = ttc_cv(dx, [t["dy"] for t in tracks], np.array([t["vx"] for t in tracks]) - v, [t["vy"] for t in tracks])
            age = np.array([t["age"] for t in tracks])
            q = np.exp(-age / self.decay)
            thr = np.where(age == 0, self.tau_vis, self.tau_lost * q)
            brake_ttc = bool(np.any((ttc < thr) & (q >= self.q_min)))
        cap_hit, cap = False, float("nan")
        if self.cap_slope > 0 and self.zone[0] <= d["ego_x"] <= self.zone[1]:
            cap = max(self.min_cap, 30.0 - self.cap_slope * self.tr.p_hat)
            cap_hit = v > cap + 0.5
        aux = dict(aux, p_hat=float(self.tr.p_hat), n_lost=int(sum(t["age"] > 0 for t in tracks)), cap=cap)
        if (brake_ttc or cap_hit) and a0 != SLOWER:
            return SLOWER, dict(aux, intervened=1)
        return a0, aux
