"""Everything the Streamlit demo needs that is not UI: agents, rendering, rollouts."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from .agents.ensemble import NumpyActorCritic, list_ensembles, load_ensemble
from .agents.belief import BeliefShield
from .agents.rules import EnsembleMean, Shield, Single, Tiered, always_slow
from .config import ROOT
from .envs import TRAIN, UADriveEnv, custom
from .envs.uadrive_env import ACTIONS

warnings.filterwarnings("ignore")

DENSITY = {1: (2, 1), 2: (3, 1), 3: (4, 2), 4: (6, 2), 5: (8, 3)}  # level -> (highway, ramp) vehicles
BEHAVIOUR = {"Normal": dict(), "Aggressive": dict(aggressive_prob=0.7), "Cut-in": dict(aggressive_prob=0.6, cutin=True)}


def available_runs() -> list[str]:
    return sorted(p.name for p in (ROOT / "models").glob("*") if (p / "ens0").is_dir() and any((p / "ens0").glob("m*.npz")))


def make_scenario(density: int, occlusion: float, behaviour: str, line_of_sight: bool, speed_offset: float = 0.0):
    h, r = DENSITY[density]
    return custom(occ_p=(occlusion, occlusion), n_highway=(h, h), n_ramp=(r, r), geometric=line_of_sight, speed_offset=speed_offset, **BEHAVIOUR[behaviour])


def thresholds(run: str, e: int, ens, quantiles=(0.8, 0.95)):
    """Validation quantiles of MI; falls back to a short on-the-fly estimate."""
    f = ROOT / "results" / run / "data" / "validation_steps.csv.gz"
    if f.exists():
        v = pd.read_csv(f, usecols=["ensemble", "mi"])
        v = v[v.ensemble == e].mi
        if len(v):
            return [max(float(np.quantile(v, q)), 1e-6) for q in quantiles]
    env, agent, mi = UADriveEnv(TRAIN), EnsembleMean(ens), []
    for s in range(12):
        o, _ = env.reset(seed=900 + s)
        done = False
        while not done:
            a, aux = agent.act(o)
            mi.append(aux["mi"])
            o, _, te, tr, _ = env.step(a)
            done = te or tr
    return [max(float(np.quantile(mi, q)), 1e-6) for q in quantiles]


PLAIN_SHIELD_TAU = 9.0  # strongest plain TTC shield in the comparison (docs: results/<run>/tables/belief_summary.csv)
BELIEF_TAU_VIS = 7.0


def make_agents(run: str, e: int = 0, quantiles=(0.8, 0.95), shield_tau: float = 4.0):
    mdir = ROOT / "models" / run
    ens = load_ensemble(mdir, e)
    t1, t2 = thresholds(run, e, ens, quantiles)
    agents = {
        "Single PPO": Single(ens.members[0], "single"),
        "Ensemble (no uncertainty use)": EnsembleMean(ens),
        "Ensemble + uncertainty tiers": Tiered(EnsembleMean(ens), "mi", t1, t2),
        "Ensemble + tiers + TTC shield": Shield(Tiered(EnsembleMean(ens), "mi", t1, t2), shield_tau),
        "TTC shield only": Shield(Single(ens.members[0], "single"), PLAIN_SHIELD_TAU),
        "Belief-based braking": BeliefShield(Single(ens.members[0], "single"), tau_vis=BELIEF_TAU_VIS, tau_lost=4.0, cap_slope=20.0),
        "Always slow": always_slow(),
    }
    full = sorted((mdir / "full").glob("s*.npz"))
    if full:
        agents["PPO trained on full observations"] = Single(NumpyActorCritic.load(full[0]), "full")
    return ens, agents, (t1, t2)


def overlay(img: np.ndarray, env: UADriveEnv, gt: dict) -> np.ndarray:
    """Dashed red boxes around vehicles the agent cannot see."""
    inner = env.env.unwrapped
    surf, veh = inner.viewer.sim_surface, inner.road.vehicles
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    for k in gt.get("hidden_vids", []):
        if k >= len(veh):
            continue
        x, y = (int(c) for c in surf.pos2pix(*veh[k].position))
        x0, y0, x1, y1 = x - 16, y - 9, x + 16, y + 9
        for a in range(x0, x1, 6):  # dashed edges
            d.line([(a, y0), (min(a + 3, x1), y0)], fill=(214, 39, 40), width=2)
            d.line([(a, y1), (min(a + 3, x1), y1)], fill=(214, 39, 40), width=2)
        for b in range(y0, y1, 6):
            d.line([(x0, b), (x0, min(b + 3, y1))], fill=(214, 39, 40), width=2)
            d.line([(x1, b), (x1, min(b + 3, y1))], fill=(214, 39, 40), width=2)
    return np.asarray(im)


def find_tracker(agent):
    """The belief tracker inside an agent wrapper chain, if any."""
    while agent is not None:
        if hasattr(agent, "tr"):
            return agent.tr
        agent = getattr(agent, "base", None)
    return None


def draw_belief(img: np.ndarray, env: UADriveEnv, tracker) -> np.ndarray:
    """Amber dashed boxes where the agent *believes* a lost vehicle currently is."""
    inner = env.env.unwrapped
    surf, ego = inner.viewer.sim_surface, inner.vehicle
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    for t in tracker.tracks:
        if t["age"] == 0:
            continue
        x, y = (int(c) for c in surf.pos2pix(ego.position[0] + t["dx"], ego.position[1] + t["dy"]))
        if not (0 <= x < im.width and 0 <= y < im.height):
            continue
        col = (240, 165, 0)
        x0, y0, x1, y1 = x - 20, y - 12, x + 20, y + 12
        for a in range(x0, x1, 8):
            d.line([(a, y0), (min(a + 4, x1), y0)], fill=col, width=2)
            d.line([(a, y1), (min(a + 4, x1), y1)], fill=col, width=2)
        for b in range(y0, y1, 8):
            d.line([(x0, b), (x0, min(b + 4, y1))], fill=col, width=2)
            d.line([(x1, b), (x1, min(b + 4, y1))], fill=col, width=2)
    return np.asarray(im)


def rollout(agent, ens, scenario, seed: int) -> dict:
    """One episode with frames (hidden vehicles outlined) and per-step uncertainty."""
    env = UADriveEnv(scenario, render_mode="rgb_array")
    agent.reset()
    obs, info = env.reset(seed=seed)
    frames, rows, done = [overlay(env.render(), env, info)], [], False
    while not done:
        P, V = ens.forward(obs)
        a, aux = agent.act(obs)
        tracker = find_tracker(agent)
        if tracker is not None:  # draw the agent's belief onto the frame of the current state
            frames[-1] = draw_belief(frames[-1], env, tracker)
        rows.append(dict(p_hat=aux.get("p_hat", np.nan), n_lost=aux.get("n_lost", np.nan), cap_kmh=aux.get("cap", np.nan) * 3.6, true_occ=env._cur["occ_p"],t=len(rows), action=ACTIONS[a], speed=info["ego_speed"] * 3.6, n_hidden=info["n_hidden"], n_visible=info["n_visible"],
                         mi=aux.get("mi", np.nan), aleatoric=aux.get("aleatoric", np.nan), tier=aux.get("tier", 0), intervened=aux.get("intervened", 0),
                         probs=P.round(3).tolist()))
        obs, _, te, tr, info = env.step(a)
        frames.append(overlay(env.render(), env, info))
        done = te or tr
    env.close()
    return dict(frames=frames, rows=rows, crashed=bool(info["crashed"]), mean_speed=float(np.mean([r["speed"] for r in rows])) / 3.6)
