"""Belief-based braking vs the observed-only TTC shield (same policy, same traffic seeds).

Families (tau_vis in {3, 5, 7} for each):
    belief_full     memory of lost vehicles + adaptive speed cap
    belief_nocap    memory of lost vehicles only
    belief_nolost   adaptive speed cap only
    belief_visible  neither: reduces to the observed-only shield (sanity check)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..agents.belief import BeliefShield
from ..agents.ensemble import list_ensembles, load_ensemble
from ..agents.rules import Shield, Single
from ..config import models_dir, results_dir
from ..envs import all_eval_scenarios, id_scenario
from ..evaluation.collect import eval_seeds
from ..evaluation.rollout import run_many
from . import intervention as IV
from . import plots

FAMILIES = {
    "belief_full": dict(tau_lost=4.0, cap_slope=20.0),
    "belief_nocap": dict(tau_lost=4.0, cap_slope=0.0),
    "belief_nolost": dict(tau_lost=0.0, cap_slope=20.0),
    "belief_visible": dict(tau_lost=0.0, cap_slope=0.0),
}
TAU_VIS = (3.0, 5.0, 7.0)
SHIELD_EXT = (9.0, 9.5, 10.0, 10.5, 11.0, 13.0)


def run_belief(cfg):
    ev, iv = cfg["evaluation"], cfg["intervention"]
    data, mdir = results_dir(cfg, "data"), models_dir(cfg)
    scen, seeds = all_eval_scenarios(iv["id_levels"], iv["ood"]), eval_seeds(cfg, iv["episodes"])
    parts = results_dir(cfg, "data", "belief_parts")
    for e in list_ensembles(mdir):
        m0 = load_ensemble(mdir, e).members[0]
        for fam, kw in FAMILIES.items():
            for tv in TAU_VIS:
                name = f"{fam}_{tv:g}"
                f = parts / f"ens{e}_{name}.csv"
                if f.exists():
                    continue
                agent = BeliefShield(Single(m0, "single"), tau_vis=tv, **kw)
                eps = pd.concat([run_many(agent, sc, seeds, ev["failure_horizon"], ev["ttc_risk_threshold"], keep_steps=False,
                                          meta=dict(ensemble=e, variant=name, family=fam, param=tv))[0] for sc in scen.values()])
                eps.to_csv(f, index=False)
                print(f"  ens{e} {name:20s} crash={eps.crashed.mean():.3f} speed={eps.mean_speed.mean():.1f} ret={eps.ret.mean():.2f}", flush=True)
    ext = results_dir(cfg, "data", "shield_ext_parts")  # stronger plain shields: is "brake more" enough?
    for e in list_ensembles(mdir):
        m0 = load_ensemble(mdir, e).members[0]
        for tau in SHIELD_EXT:
            name, f = f"single_shield_{tau:g}", ext / f"ens{e}_single_shield_{tau:g}.csv"
            if f.exists():
                continue
            eps = pd.concat([run_many(Shield(Single(m0, "single"), tau), sc, seeds, ev["failure_horizon"], ev["ttc_risk_threshold"], keep_steps=False,
                                      meta=dict(ensemble=e, variant=name, family="single_shield", param=tau))[0] for sc in scen.values()])
            eps.to_csv(f, index=False)
            print(f"  ens{e} {name:20s} crash={eps.crashed.mean():.3f} speed={eps.mean_speed.mean():.1f} ret={eps.ret.mean():.2f}", flush=True)
    analyse_belief(cfg)
    occlusion_estimate(cfg)


def occlusion_estimate(cfg):
    """How well does the agent's online estimate p_hat track the true occlusion level?"""
    mdir, tab = models_dir(cfg), results_dir(cfg, "tables")
    m0 = load_ensemble(mdir, 0).members[0]
    rows = []
    for p in (0.0, 0.2, 0.4, 0.6, 0.8):
        agent = BeliefShield(Single(m0, "single"), tau_vis=5, **FAMILIES["belief_full"])
        _, st = run_many(agent, id_scenario(p), range(30000, 30030), keep_steps=True)
        rows.append(dict(true_occ_p=p, mean_p_hat=float(st.p_hat.mean()), steps=len(st)))
    d = pd.DataFrame(rows)
    d["corr_with_truth"] = float(np.corrcoef(d.true_occ_p, d.mean_p_hat)[0, 1])
    d.to_csv(tab / "belief_occlusion_estimate.csv", index=False)
    print(d.round(3).to_string(index=False))


def analyse_belief(cfg):
    data, tab, fig = results_dir(cfg, "data"), results_dir(cfg, "tables"), results_dir(cfg, "figures")
    parts = results_dir(cfg, "data", "belief_parts")
    new = pd.concat([pd.read_csv(f) for f in sorted(parts.glob("*.csv"))])
    old = pd.read_csv(data / "intervention_episodes.csv")
    ext = [pd.read_csv(f) for f in sorted(results_dir(cfg, "data", "shield_ext_parts").glob("*.csv"))]
    both = pd.concat([old[~old.variant.isin(new.variant.unique())], new] + ext)
    both.to_csv(data / "belief_comparison_episodes.csv", index=False)
    rng = np.random.default_rng(cfg["seed"])
    summ = IV.summarise(both)
    summ.to_csv(tab / "belief_summary.csv", index=False)
    keep = ["single_shield", "ens_tiered", "ens_mean", "single"] + sorted(new.family.unique())
    for g in ("id", "ood"):
        plots.pareto(summ[summ.family.isin(keep)], fig / f"belief_pareto_{g}.png", g)
    sel = {f: IV._select(summ, f) for f in summ.family.unique()}
    pairs = [("belief_full", "single_shield"), ("belief_visible", "single_shield"), ("belief_full", "belief_nolost"), ("belief_full", "belief_nocap"),
             ("belief_full", "belief_visible"), ("belief_full", "ens_mean"), ("belief_full", "ens_tiered")]
    rows = []
    for fa, fb in pairs:
        a, b = sel.get(fa), sel.get(fb)
        if a is None or b is None:
            continue
        for g in ("ood", "id"):
            sub = both[both.group == g]
            for m in ("ret", "crashed", "mean_speed"):
                d, lo, hi, n = IV._paired(sub, a, b, m, rng)
                rows.append(dict(a=a, b=b, group=g, metric=m, diff=d, lo=lo, hi=hi, n_pairs=n))
    pd.DataFrame(rows).to_csv(tab / "belief_paired.csv", index=False)
    ms = []
    for g in ("ood", "id"):
        for fam in sorted(new.family.unique()):
            for _, r in summ[(summ.family == fam) & (summ.group == g)].iterrows():
                c = IV._interp_crash(summ[(summ.family == "single_shield") & (summ.group == g)], r.speed)
                ms.append(dict(group=g, variant=r.variant, speed=r.speed, crash=r.crash, shield_crash_at_same_speed=c, crash_diff=r.crash - c if not np.isnan(c) else np.nan))
    pd.DataFrame(ms).to_csv(tab / "belief_matched_speed.csv", index=False)
    print("belief tables written")
