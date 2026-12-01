"""RQ3: does acting on uncertainty improve the safety/efficiency trade-off?

Operating thresholds are set on a held-out *validation* rollout (never on test
episodes).  All rule variants are evaluated on identical traffic seeds, so
comparisons are paired.  Operating points are *selected* on in-distribution
scenarios and *compared* on OOD scenarios, to avoid selecting and testing on the
same episodes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..agents.ensemble import NumpyActorCritic, list_ensembles, load_ensemble
from ..agents.rules import EnsembleMean, EnsemblePessimistic, Shield, Single, Tiered, always_slow, cruise, LSTMAgent
from ..config import models_dir, results_dir
from ..envs import all_eval_scenarios
from ..evaluation.collect import eval_seeds
from ..evaluation.rollout import run_many
from . import plots

METRICS = ["crashed", "mean_speed", "ret", "near_miss", "unnecessary_brake_rate", "intervention_rate"]


def build_variants(cfg, e: int, val: pd.DataFrame):
    """Return [(name, family, param, agent)] for ensemble replicate ``e``."""
    mdir = models_dir(cfg)
    ens = load_ensemble(mdir, e)
    m0 = ens.members[0]
    v = val[val.ensemble == e]
    q = lambda col, p: max(float(np.quantile(v[col], p)), 1e-6)
    out = [
        ("ens_mean", "ens_mean", 0.0, EnsembleMean(ens)),
        ("single", "single", 0.0, Single(m0, "single")),
        ("always_slow", "always_slow", 0.0, always_slow()),
        ("cruise", "cruise", 0.0, cruise()),
    ]
    full = sorted((mdir / "full").glob("s*.npz"))
    if full:
        out.append(("ppo_full_obs", "ppo_full_obs", 0.0, Single(NumpyActorCritic.load(full[e % len(full)]), "ppo_full_obs")))
    lstm = sorted((mdir / "lstm").glob("s*.zip"))
    if lstm:
        try:
            from sb3_contrib import RecurrentPPO

            out.append(("ppo_lstm", "ppo_lstm", 0.0, LSTMAgent(RecurrentPPO.load(str(lstm[e % len(lstm)]), device="cpu"))))
        except Exception as exc:  # torch missing or model unreadable
            print(f"  (lstm baseline skipped: {exc!r})")
    qs = cfg["rules"]["tiered_quantiles"]
    for qm, qh in qs:
        out.append((f"ens_tiered_q{qh:g}", "ens_tiered", qh, Tiered(EnsembleMean(ens), "mi", q("mi", qm), q("mi", qh))))
        out.append((f"single_tiered_q{qh:g}", "single_tiered", qh, Tiered(Single(m0), "ent_single", q("ent_single", qm), q("ent_single", qh))))
    for lam in cfg["rules"]["pessimistic_lambdas"]:
        out.append((f"ens_pess_{lam:g}", "ens_pess", lam, EnsemblePessimistic(ens, lam)))
    mid = qs[len(qs) // 2]
    for tau in cfg["rules"]["shield_taus"]:
        out.append((f"single_shield_{tau:g}", "single_shield", tau, Shield(Single(m0), tau)))
        out.append((f"ens_shield_{tau:g}", "ens_shield", tau, Shield(EnsembleMean(ens), tau)))
        out.append((f"ens_tiered_shield_{tau:g}", "ens_tiered_shield", tau, Shield(Tiered(EnsembleMean(ens), "mi", q("mi", mid[0]), q("mi", mid[1])), tau)))
    return out


def run_intervention(cfg):
    ev, iv = cfg["evaluation"], cfg["intervention"]
    mdir, data = models_dir(cfg), results_dir(cfg, "data")
    val = pd.read_csv(data / "validation_steps.csv.gz")
    scen = all_eval_scenarios(iv["id_levels"], iv["ood"])
    seeds = eval_seeds(cfg, iv["episodes"])
    parts = results_dir(cfg, "data", "intervention_parts")  # one file per (ensemble, variant): resumable
    for e in list_ensembles(mdir):
        for name, fam, par, agent in build_variants(cfg, e, val):
            f = parts / f"ens{e}_{name}.csv"
            if f.exists():
                continue
            eps = pd.concat([
                run_many(agent, sc, seeds, ev["failure_horizon"], ev["ttc_risk_threshold"], keep_steps=False, meta=dict(ensemble=e, variant=name, family=fam, param=par))[0]
                for sc in scen.values()])
            eps.to_csv(f, index=False)
            print(f"  ens{e} {name:24s} crash={eps.crashed.mean():.2f} speed={eps.mean_speed.mean():.1f} ret={eps.ret.mean():.2f}", flush=True)
    pd.concat([pd.read_csv(f) for f in sorted(parts.glob("*.csv"))]).to_csv(data / "intervention_episodes.csv", index=False)
    analyse_intervention(cfg)


# ------------------------------------------------------------------ analysis
def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["family", "variant", "param", "group"]).agg(
        crash=("crashed", "mean"), speed=("mean_speed", "mean"), ret=("ret", "mean"), near_miss=("near_miss", "mean"),
        unnec_brake=("unnecessary_brake_rate", "mean"), intervention=("intervention_rate", "mean"), n=("crashed", "size")).reset_index()
    return g


def _paired(df, a, b, metric, rng, B=500):
    """Mean(a - b) with a bootstrap over (ensemble, scenario, seed) triples."""
    k = ["ensemble", "scenario", "seed"]
    x = df[df.variant == a].set_index(k)[metric]
    y = df[df.variant == b].set_index(k)[metric]
    d = (x - y.reindex(x.index)).dropna()
    if d.empty:
        return np.nan, np.nan, np.nan, 0
    v = d.values
    boots = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]
    return float(v.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), len(v)


def _select(summary, family, group="id"):
    """Operating point of a family chosen on in-distribution return."""
    s = summary[(summary.family == family) & (summary.group == group)]
    return None if s.empty else s.sort_values("ret", ascending=False).iloc[0].variant


def _interp_crash(curve: pd.DataFrame, speed: float):
    c = curve.sort_values("speed")
    if len(c) < 2 or not (c.speed.min() <= speed <= c.speed.max()):
        return np.nan
    return float(np.interp(speed, c.speed, c.crash))


def analyse_intervention(cfg):
    data, tab, fig = results_dir(cfg, "data"), results_dir(cfg, "tables"), results_dir(cfg, "figures")
    df = pd.read_csv(data / "intervention_episodes.csv")
    rng = np.random.default_rng(cfg["seed"])
    summ = summarise(df)
    summ.to_csv(tab / "intervention_summary.csv", index=False)
    by_sc = df.groupby(["variant", "scenario"]).agg(crash=("crashed", "mean"), speed=("mean_speed", "mean"), ret=("ret", "mean")).reset_index()
    by_sc.to_csv(tab / "intervention_by_scenario.csv", index=False)

    for g in ("id", "ood"):
        plots.pareto(summ.rename(columns={}), fig / f"rq3_pareto_{g}.png", g)

    sel = {f: _select(summ, f) for f in summ.family.unique()}
    pairs = [("ens_tiered", "ens_mean"), ("ens_tiered", "single_tiered"), ("ens_tiered", "single_shield"), ("ens_tiered_shield", "single_shield"),
             ("ens_shield", "single_shield"), ("ens_pess", "ens_mean"), ("ens_tiered", "ppo_lstm"), ("ens_tiered", "always_slow"), ("ens_mean", "single"), ("ens_mean", "ppo_lstm")]
    rows = []
    for fa, fb in pairs:
        a, b = sel.get(fa), sel.get(fb)
        if a is None or b is None:
            continue
        for g in ("ood", "id"):
            sub = df[df.group == g]
            for m in ("ret", "crashed", "mean_speed"):
                d, lo, hi, n = _paired(sub, a, b, m, rng)
                rows.append(dict(a=a, b=b, group=g, metric=m, diff=d, lo=lo, hi=hi, n_pairs=n, note="operating points selected on ID return" + ("" if g == "ood" else " (optimistic on ID)")))
    pd.DataFrame(rows).to_csv(tab / "intervention_paired.csv", index=False)

    ms = []
    for g in ("ood", "id"):
        for fam in ("ens_tiered", "ens_pess", "ens_tiered_shield"):
            for _, r in summ[(summ.family == fam) & (summ.group == g)].iterrows():
                for ref in ("single_shield", "single_tiered"):
                    curve = summ[(summ.family == ref) & (summ.group == g)]
                    c = _interp_crash(curve, r.speed)
                    ms.append(dict(group=g, variant=r.variant, speed=r.speed, crash=r.crash, reference=ref, ref_crash_at_same_speed=c, crash_diff=r.crash - c if not np.isnan(c) else np.nan))
    pd.DataFrame(ms).to_csv(tab / "intervention_matched_speed.csv", index=False)
    print("intervention tables + figures written")
