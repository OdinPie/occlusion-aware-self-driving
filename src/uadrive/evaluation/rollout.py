"""Episode rollouts with per-step logging and failure labels.

Failure labels (computed from simulator ground truth, never visible to agents):

* ``y_collision``  the ego crashes within the next ``H`` decision steps (seconds)
* ``y_risk``       crash, or constant-velocity TTC to any vehicle (true state,
                   including hidden ones) drops below ``ttc_thr`` within ``H`` steps
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..envs import UADriveEnv
from ..envs.uadrive_env import SLOWER

COVARIATES = ["ego_speed", "ego_x", "occ_p", "n_visible", "n_hidden", "n_total", "ttc_true", "ttc_obs"]


def run_episode(env: UADriveEnv, agent, seed: int, H: int = 3, ttc_thr: float = 1.5, keep_steps: bool = True, log_obs: bool = False):
    agent.reset()
    obs, info = env.reset(seed=seed)
    rows, ret, done, t = [], 0.0, False, 0
    while not done:
        a, aux = agent.act(obs)
        row = {k: float(info[k]) for k in COVARIATES}
        row["critical_hidden"] = int(info["critical_hidden"])
        row.update(t=t, action=int(a))
        if log_obs:
            row.update({f"o{i}": float(v) for i, v in enumerate(obs)})
        row.update({k: float(v) for k, v in aux.items() if isinstance(v, (int, float, np.floating, np.integer))})
        obs, r, term, trunc, info = env.step(a)
        row["crash_after"] = int(info["crashed"])
        row["ttc_after"] = float(info["ttc_true"])
        ret += r
        rows.append(row)
        t += 1
        done = term or trunc

    crash = np.array([r["crash_after"] for r in rows], dtype=bool)
    ttc_after = np.array([r["ttc_after"] for r in rows])
    risk = crash | (ttc_after < ttc_thr)
    for i, row in enumerate(rows):
        w = slice(i, i + H)
        row["y_collision"] = int(crash[w].any())
        row["y_risk"] = int(risk[w].any())

    speeds = np.array([r["ego_speed"] for r in rows])
    ttc_before = np.array([r["ttc_true"] for r in rows])
    acts = np.array([r["action"] for r in rows])
    summary = dict(
        seed=seed,
        crashed=int(crash.any()),
        near_miss=int(risk.any()),
        n_steps=len(rows),
        mean_speed=float(speeds.mean()),
        ret=float(ret),
        min_ttc=float(min(ttc_before.min(), ttc_after.min())),
        brake_rate=float((acts == SLOWER).mean()),
        unnecessary_brake_rate=float(((acts == SLOWER) & (ttc_before >= 5.0)).mean()),
        intervention_rate=float(np.mean([r.get("intervened", 0) for r in rows])),
    )
    return summary, (rows if keep_steps else None)


def run_many(agent, scenario, seeds, H=3, ttc_thr=1.5, keep_steps=True, meta=None, log_obs=False):
    """Run ``agent`` on ``scenario`` for each seed; return (episodes_df, steps_df)."""
    env = UADriveEnv(scenario)
    meta = meta or {}
    eps, steps = [], []
    for k, sd in enumerate(seeds):
        s, rows = run_episode(env, agent, int(sd), H, ttc_thr, keep_steps, log_obs)
        s.update(scenario=scenario.name, group=scenario.group, episode=k, **meta)
        eps.append(s)
        if rows:
            for r in rows:
                r.update(scenario=scenario.name, group=scenario.group, episode=k, **meta)
            steps.extend(rows)
    return pd.DataFrame(eps), (pd.DataFrame(steps) if steps else pd.DataFrame())
