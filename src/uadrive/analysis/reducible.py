"""RQ4: is high uncertainty *reducible by waiting*?

At moments where the ensemble's epistemic MI exceeds a validation quantile, the
simulator is forked (deep copy, identical traffic and sensor-noise state) into

    wait     : brake for W steps
    proceed  : let the pass-through policy act for W steps

and the two futures are compared on (i) how much the uncertainty changed, (ii)
whether the previously hidden critical vehicle became visible, (iii) whether a
collision occurred inside the window.  Finally we test whether the *current*
signals (MI, aleatoric, their ratio) predict which high-uncertainty states
resolve after waiting.  Only the pass-through policy and braking are compared; no
claim is made that waiting is a good policy in general.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..agents.ensemble import list_ensembles, load_ensemble
from ..agents.rules import EnsembleMean
from ..config import models_dir, results_dir
from ..envs import UADriveEnv, all_eval_scenarios
from ..envs.uadrive_env import SLOWER
from . import plots

RESOLVED_DROP = 0.3  # a state "resolves" if MI falls by >= 30% after the window


def _branch(env0, agent, obs0, info0, W, mode):
    env, obs, crashed, min_ttc, done, info = copy.deepcopy(env0), obs0.copy(), False, 10.0, False, info0
    for _ in range(W):
        a = SLOWER if mode == "wait" else agent.act(obs)[0]
        obs, _, te, tr, info = env.step(a)
        crashed |= bool(info["crashed"])
        min_ttc = min(min_ttc, info["ttc_true"])
        if te or tr:
            done = True
            break
    aux = None if done else agent.act(obs)[1]
    revealed = bool(info0["critical_hidden"] and info0["crit_vid"] in set(info["visible_vids"]))
    return dict(crash=int(crashed), min_ttc=min_ttc, done=int(done), mi=np.nan if aux is None else aux["mi"], n_hidden=info["n_hidden"], revealed=int(revealed), speed=info["ego_speed"])


def run_reducible(cfg):
    rc, ev = cfg["reducible"], cfg["evaluation"]
    mdir, data = models_dir(cfg), results_dir(cfg, "data")
    val = pd.read_csv(data / "validation_steps.csv.gz")
    scen = all_eval_scenarios(cfg["intervention"]["id_levels"], cfg["intervention"]["ood"])
    W, rows = rc["wait_steps"], []
    for e in list_ensembles(mdir):
        agent = EnsembleMean(load_ensemble(mdir, e))
        thr = float(np.quantile(val[val.ensemble == e].mi, rc["high_quantile"]))
        for sname, sc in scen.items():
            env = UADriveEnv(sc)
            for k in range(rc["episodes"]):
                obs, info = env.reset(seed=ev["eval_seed_offset"] + 20000 + k)
                agent.reset()
                done, forks, t = False, 0, 0
                while not done:
                    a, aux = agent.act(obs)
                    if aux["mi"] >= thr and forks < rc["forks_per_episode"]:
                        w, p = _branch(env, agent, obs, info, W, "wait"), _branch(env, agent, obs, info, W, "proceed")
                        row = dict(ensemble=e, scenario=sname, group=sc.group, seed=k, t=t, mi0=aux["mi"], aleatoric0=aux["aleatoric"], total0=aux["total_entropy"],
                                   ratio0=aux["mi"] / (aux["total_entropy"] + 1e-9), n_hidden0=info["n_hidden"], critical_hidden0=int(info["critical_hidden"]), thr=thr)
                        row.update({f"{k2}_wait": v for k2, v in w.items()})
                        row.update({f"{k2}_proceed": v for k2, v in p.items()})
                        rows.append(row)
                        forks += 1
                    obs, _, te, tr, info = env.step(a)
                    done, t = te or tr, t + 1
        print(f"  ens{e}: {len(rows)} forks so far", flush=True)
    pd.DataFrame(rows).to_csv(data / "reducible_forks.csv", index=False)
    analyse_reducible(cfg)


def _auc(y, s):
    y = np.asarray(y)
    return np.nan if len(y) < 10 or y.min() == y.max() else float(roc_auc_score(y, s))


def analyse_reducible(cfg):
    data, tab, fig = results_dir(cfg, "data"), results_dir(cfg, "tables"), results_dir(cfg, "figures")
    df = pd.read_csv(data / "reducible_forks.csv")
    rng = np.random.default_rng(cfg["seed"])
    if df.empty:
        print("no high-uncertainty states were found")
        return
    df["d_mi_wait"] = df.mi_wait - df.mi0
    df["d_mi_proceed"] = df.mi_proceed - df.mi0
    df["resolved_wait"] = (df.d_mi_wait <= -RESOLVED_DROP * df.mi0).astype(float).where(df.mi_wait.notna())
    ok = df.dropna(subset=["resolved_wait"])

    def ci(v):
        v = np.asarray(v, dtype=float)
        v = v[~np.isnan(v)]
        b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(500)] if len(v) else [np.nan]
        return float(v.mean()) if len(v) else np.nan, float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

    rows = []
    for g, d in [("all", df)] + list(df.groupby("group")):
        dd = d.dropna(subset=["mi_wait", "mi_proceed"])
        m, lo, hi = ci(dd.d_mi_wait - dd.d_mi_proceed)
        rows.append(dict(group=g, n_forks=len(d), frac_resolved_after_wait=float(d.resolved_wait.mean()), d_mi_wait_minus_proceed=m, lo=lo, hi=hi,
                         crash_wait=float(d.crash_wait.mean()), crash_proceed=float(d.crash_proceed.mean()),
                         crash_diff_wait_minus_proceed=float((d.crash_wait - d.crash_proceed).mean()),
                         frac_critical_revealed_wait=float(d.revealed_wait[d.critical_hidden0 == 1].mean()) if (d.critical_hidden0 == 1).any() else np.nan))
    pd.DataFrame(rows).to_csv(tab / "reducible_summary.csv", index=False)

    pred = []
    for sig in ("mi0", "aleatoric0", "total0", "ratio0", "n_hidden0", "critical_hidden0"):
        y, s = ok.resolved_wait.values, ok[sig].values
        b = [_auc(y[ii], s[ii]) for ii in (rng.integers(0, len(y), len(y)) for _ in range(300))]
        pred.append(dict(signal=sig, auroc_predicts_resolution=_auc(y, s), lo=float(np.nanpercentile(b, 2.5)) if len(y) > 10 else np.nan, hi=float(np.nanpercentile(b, 97.5)) if len(y) > 10 else np.nan, n=len(y)))
    pd.DataFrame(pred).to_csv(tab / "reducible_prediction.csv", index=False)
    plots.delta_mi_hist(df.dropna(subset=["d_mi_wait", "d_mi_proceed"]), fig / "rq4_delta_mi.png")
    print("reducible tables + figures written")
