"""Stage `collect`: log uncertainty signals + ground-truth labels for the validity study.

For every ensemble replicate the pass-through policy (`ens_mean`, behaviour is not
altered by uncertainty) is rolled out on the validation distribution and on every
ID / OOD evaluation scenario.  Seeds are shared across ensembles (common random numbers).
"""
from __future__ import annotations

import pandas as pd

from ..agents.ensemble import list_ensembles, load_ensemble
from ..agents.rules import EnsembleMean
from ..config import models_dir, results_dir
from ..envs import TRAIN, all_eval_scenarios
from .rollout import run_many


def eval_seeds(cfg, n):
    return [cfg["evaluation"]["eval_seed_offset"] + i for i in range(n)]


def val_seeds(cfg):
    return [cfg["evaluation"]["val_seed_offset"] + i for i in range(cfg["evaluation"]["val_episodes"])]


def collect_validity_data(cfg):
    ev = cfg["evaluation"]
    H, thr = ev["failure_horizon"], ev["ttc_risk_threshold"]
    mdir, out = models_dir(cfg), results_dir(cfg, "data")
    scenarios = all_eval_scenarios(ev["id_levels"], ev["ood"])
    steps_all, eps_all, val_all = [], [], []
    for e in list_ensembles(mdir):
        agent = EnsembleMean(load_ensemble(mdir, e))
        _, v = run_many(agent, TRAIN, val_seeds(cfg), H, thr, meta=dict(ensemble=e))
        val_all.append(v)
        for name, sc in scenarios.items():
            eps, st = run_many(agent, sc, eval_seeds(cfg, ev["episodes_per_condition"]), H, thr, meta=dict(ensemble=e))
            eps_all.append(eps)
            steps_all.append(st)
            print(f"  ens{e} {name:15s} crash={eps.crashed.mean():.2f} speed={eps.mean_speed.mean():.1f} mi={st.mi.mean():.3f}", flush=True)
    pd.concat(steps_all).to_csv(out / "validity_steps.csv.gz", index=False)
    pd.concat(eps_all).to_csv(out / "validity_episodes.csv", index=False)
    pd.concat(val_all).to_csv(out / "validation_steps.csv.gz", index=False)
    print(f"saved to {out}")
