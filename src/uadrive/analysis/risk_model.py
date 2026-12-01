"""Supervised risk ensemble: bootstrapped MLPs predicting near-term collision from the observation.

Stages (CLI): risk-collect -> risk-analyse -> risk-intervene
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.neural_network import MLPClassifier

from ..agents.ensemble import list_ensembles, load_ensemble
from ..agents.rules import EnsembleMean, EpsilonRandom, RiskShield
from ..config import models_dir, results_dir
from ..envs import TRAIN, all_eval_scenarios
from ..evaluation.collect import eval_seeds
from ..evaluation.rollout import run_many
from . import intervention as IV
from . import plots, validity as V

OBS = [f"o{i}" for i in range(35)]


# ------------------------------------------------------------------ model
class RiskEnsemble:
    def __init__(self, mean, scale, members, hist):
        self.mean, self.scale, self.members, self.hist = mean, scale, members, hist

    def predict(self, X):
        x = (np.asarray(X, dtype=float) - self.mean) / self.scale
        ps = []
        for Ws, bs in self.members:
            h = x
            for W, b in zip(Ws[:-1], bs[:-1]):
                h = np.maximum(h @ W + b, 0.0)
            ps.append(1.0 / (1.0 + np.exp(-(h @ Ws[-1] + bs[-1])[:, 0])))
        P = np.stack(ps)
        return P.mean(0), P.std(0)

    def save(self, path):
        d = dict(mean=self.mean, scale=self.scale, hist=np.array(self.hist), n=np.array(len(self.members)), L=np.array(len(self.members[0][0])))
        for m, (Ws, bs) in enumerate(self.members):
            for l, (W, b) in enumerate(zip(Ws, bs)):
                d[f"W{m}_{l}"], d[f"b{m}_{l}"] = W, b
        np.savez(path, **d)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        members = [([z[f"W{m}_{l}"] for l in range(int(z["L"]))], [z[f"b{m}_{l}"] for l in range(int(z["L"]))]) for m in range(int(z["n"]))]
        return cls(z["mean"], z["scale"], members, bool(z["hist"]))


def features(df: pd.DataFrame, hist: bool) -> np.ndarray:
    cur = df[OBS].values
    if not hist:
        return cur
    g = df.groupby("ekey")[OBS]
    p1 = g.shift(1).fillna(0.0).values
    p2 = g.shift(2).fillna(0.0).values
    return np.hstack([cur, p1, p2])


def fit_risk_ensemble(train: pd.DataFrame, label: str, hist: bool, members: int, hidden, seed: int) -> RiskEnsemble:
    X, y = features(train, hist), train[label].values
    mean, scale = X.mean(0), X.std(0) + 1e-6
    Z = (X - mean) / scale
    keys = train.ekey.values
    uniq, inv = np.unique(keys, return_inverse=True)
    idx = [np.where(inv == i)[0] for i in range(len(uniq))]
    rng, ms = np.random.default_rng(seed), []
    for m in range(members):
        rows = np.concatenate([idx[k] for k in rng.integers(0, len(uniq), len(uniq))])  # episode bootstrap
        clf = MLPClassifier(hidden, alpha=1e-3, max_iter=150, early_stopping=True, n_iter_no_change=8, random_state=seed + m)
        clf.fit(Z[rows], y[rows])
        ms.append(([c.copy() for c in clf.coefs_], [b.copy() for b in clf.intercepts_]))
    return RiskEnsemble(mean, scale, ms, hist)


def _prep(df):
    df = df.copy()
    df["ekey"] = df.ensemble.astype(str) + "|" + df.kind + "|" + df.scenario + "|" + df.episode.astype(str)
    return df.sort_values(["ekey", "t"]).reset_index(drop=True)


# ------------------------------------------------------------------ stage 1: data
def risk_collect(cfg):
    ev, rk = cfg["evaluation"], cfg["risk"]
    H, thr = ev["failure_horizon"], ev["ttc_risk_threshold"]
    parts = results_dir(cfg, "data", "risk_parts")
    mdir, scen = models_dir(cfg), all_eval_scenarios(ev["id_levels"], ev["ood"])
    for e in list_ensembles(mdir):
        base = EnsembleMean(load_ensemble(mdir, e))
        jobs = []
        for kind, off in (("pure", 0), ("eps", 50000)):
            seeds = [rk["train_seed_offset"] + e * 100000 + off + i for i in range(rk["train_episodes"])]
            agent = base if kind == "pure" else EpsilonRandom(base, rk["epsilon"], seed=e)
            jobs.append(("train", kind, TRAIN, seeds, agent))
        jobs.append(("val", "pure", TRAIN, [ev["val_seed_offset"] + 5000 + e * 1000 + i for i in range(rk["val_episodes"])], base))
        for name, sc in scen.items():
            jobs.append(("test", "pure", sc, eval_seeds(cfg, ev["episodes_per_condition"]), base))
        for split, kind, sc, seeds, agent in jobs:
            f = parts / f"{split}_e{e}_{kind}_{sc.name}.csv.gz"
            if f.exists():
                continue
            _, st = run_many(agent, sc, seeds, H, thr, keep_steps=True, meta=dict(ensemble=e, kind=kind, split=split), log_obs=True)
            st.to_csv(f, index=False)
            print(f"  {f.name}: {len(st)} steps, y_collision={st.y_collision.mean():.3f}", flush=True)
    data = results_dir(cfg, "data")
    for split in ("train", "val", "test"):
        pd.concat([pd.read_csv(f) for f in sorted(parts.glob(f"{split}_*.csv.gz"))]).to_csv(data / f"risk_{split}.csv.gz", index=False)


# ------------------------------------------------------------------ stage 2: validity of the risk ensemble
def _load_or_fit(cfg, hist, label="y_collision"):
    rk = cfg["risk"]
    f = models_dir(cfg) / "risk" / f"risk_{'hist' if hist else 'cur'}.npz"
    if f.exists():
        return RiskEnsemble.load(f)
    f.parent.mkdir(parents=True, exist_ok=True)
    train = _prep(pd.read_csv(results_dir(cfg, "data") / "risk_train.csv.gz"))
    m = fit_risk_ensemble(train, label, hist, rk["members"], tuple(rk["hidden"]), cfg["seed"])
    m.save(f)
    return m


def _score(df, model):
    m, s = model.predict(features(df, model.hist))
    return m, s


def risk_analyse(cfg):
    tab, fig, data = results_dir(cfg, "tables"), results_dir(cfg, "figures"), results_dir(cfg, "data")
    rng = np.random.default_rng(cfg["seed"])
    test = _prep(pd.read_csv(data / "risk_test.csv.gz"))
    for hist in (False, True):
        tag = "hist" if hist else "cur"
        m, s = _score(test, _load_or_fit(cfg, hist))
        test[f"risk_{tag}_mean"], test[f"risk_{tag}_std"] = m, s
    d = V.prepare(test.drop(columns=["ekey"]).assign(kind="test"))
    sigs = ["risk_hist_mean", "risk_cur_mean", "risk_hist_std", "risk_cur_std", "mi", "neg_ttc_obs", "occ_p"]
    scopes = {"ALL": d, "ID": d[d.group == "id"], "OOD": d[d.group == "ood"]}
    rows = []
    for scope, dd in scopes.items():
        cl = V._Clusters(dd.ekey.values)
        for label in V.LABELS:
            y = dd[label].values
            for sg in sigs:
                p = V._auc(y, dd[sg].values)
                b = [V._auc(y[ii], dd[sg].values[ii]) for ii in (cl.resample(rng) for _ in range(V.B_BOOT))]
                rows.append(dict(scope=scope, label=label, signal=sg, auroc=p, lo=np.nanpercentile(b, 2.5), hi=np.nanpercentile(b, 97.5), n_pos=int(y.sum())))
    pd.DataFrame(rows).to_csv(tab / "risk_auroc.csv", index=False)

    y, groups, cl = d.y_collision.values, d.gkey.values, V._Clusters(d.ekey.values)
    inc = []

    def delta(feats_base, feats_new, name, base):
        pb, pn = V._oof(d[feats_base].values, y, groups), V._oof(d[feats_new].values, y, groups)
        bs = []
        for _ in range(V.B_BOOT):
            ii = cl.resample(rng)
            bs.append(V._auc(y[ii], pn[ii]) - V._auc(y[ii], pb[ii]))
        inc.append(dict(base=base, added=name, auroc_base=V._auc(y, pb), auroc_with=V._auc(y, pn), delta=V._auc(y, pn) - V._auc(y, pb), lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5)))

    for base, fb in (("A", V.FEATS_A), ("B", V.FEATS_B)):
        for sg in ("risk_cur_mean", "risk_hist_mean", "mi"):
            delta(fb, fb + [sg], sg, base)
    for tag in ("cur", "hist"):  # H7: does disagreement add beyond the mean?
        delta(V.FEATS_B + [f"risk_{tag}_mean"], V.FEATS_B + [f"risk_{tag}_mean", f"risk_{tag}_std"], f"risk_{tag}_std (beyond mean)", f"B+risk_{tag}_mean")
    pd.DataFrame(inc).to_csv(tab / "risk_incremental.csv", index=False)

    trk = []
    ref = d[(d.group == "id") & d.occ_p.between(0.2, 0.4)]
    for sc, dd in d[d.group == "ood"].groupby("scenario"):
        r = d[(d.group == "id") & (d.occ_p > 0.55)] if dd.occ_p.mean() > 0.7 else ref
        both = pd.concat([r.assign(_o=0), dd.assign(_o=1)])
        for sg in ("risk_hist_mean", "risk_hist_std", "risk_cur_std", "mi"):
            trk.append(dict(scenario=sc, signal=sg, auroc_ood_vs_id=V._auc(both._o.values, both[sg].values)))
    idr = d[(d.group == "id") | (d.scenario == "occ_extreme")]
    for sg in ("risk_hist_mean", "risk_hist_std", "mi"):
        trk.append(dict(scenario="(spearman with occ_p)", signal=sg, auroc_ood_vs_id=float(spearmanr(idr.occ_p, idr[sg]).correlation)))
    pd.DataFrame(trk).to_csv(tab / "risk_tracking.csv", index=False)
    print(pd.DataFrame(rows).query("scope!='ALL' and label=='y_collision'").pivot_table(index="signal", columns="scope", values="auroc").round(3))
    print(pd.DataFrame(inc)[["base", "added", "delta", "lo", "hi"]].round(3).to_string(index=False))


# ------------------------------------------------------------------ stage 3: shield with the risk score
def risk_intervene(cfg):
    ev, iv, rk = cfg["evaluation"], cfg["intervention"], cfg["risk"]
    data, mdir = results_dir(cfg, "data"), models_dir(cfg)
    val = _prep(pd.read_csv(data / "risk_val.csv.gz"))
    models = {"cur": _load_or_fit(cfg, False), "hist": _load_or_fit(cfg, True)}
    scores = {}
    for tag, mdl in models.items():
        m, s = _score(val, mdl)
        scores[(tag, "mean")], scores[(tag, "ucb")] = m, m + s
    scen, seeds = all_eval_scenarios(iv["id_levels"], iv["ood"]), eval_seeds(cfg, iv["episodes"])
    parts = results_dir(cfg, "data", "risk_intervention_parts")
    for e in list_ensembles(mdir):
        ens = load_ensemble(mdir, e)
        for (tag, mode), sc_ in scores.items():
            for q in rk["shield_quantiles"]:
                name = f"risk_{tag}_{mode}_q{q:g}"
                f = parts / f"ens{e}_{name}.csv"
                if f.exists():
                    continue
                agent = RiskShield(EnsembleMean(ens), models[tag], float(np.quantile(sc_, q)), mode)
                eps = pd.concat([run_many(agent, sc, seeds, ev["failure_horizon"], ev["ttc_risk_threshold"], keep_steps=False, meta=dict(ensemble=e, variant=name, family=f"risk_{tag}_{mode}", param=q))[0] for sc in scen.values()])
                eps.to_csv(f, index=False)
                print(f"  ens{e} {name:26s} crash={eps.crashed.mean():.2f} speed={eps.mean_speed.mean():.1f} ret={eps.ret.mean():.2f}", flush=True)
    new = pd.concat([pd.read_csv(f) for f in sorted(parts.glob("*.csv"))])
    old = pd.read_csv(data / "intervention_episodes.csv")
    both = pd.concat([old[~old.variant.isin(new.variant.unique())], new])
    tab, fig, rng = results_dir(cfg, "tables"), results_dir(cfg, "figures"), np.random.default_rng(cfg["seed"])
    summ = IV.summarise(both)
    summ.to_csv(tab / "risk_intervention_summary.csv", index=False)
    keep = ["single_shield", "ens_tiered", "ens_mean", "always_slow"] + sorted(new.family.unique())
    for g in ("id", "ood"):
        plots.pareto(summ[summ.family.isin(keep)], fig / f"risk_pareto_{g}.png", g)
    sel = {f: IV._select(summ, f) for f in summ.family.unique()}
    pairs = [("risk_hist_mean", "single_shield"), ("risk_hist_ucb", "single_shield"), ("risk_hist_ucb", "risk_hist_mean"), ("risk_hist_mean", "risk_cur_mean"), ("risk_hist_mean", "ens_mean"), ("risk_hist_mean", "ens_tiered")]
    rows = []
    for fa, fb in pairs:
        a, b = sel.get(fa), sel.get(fb)
        if a is None or b is None:
            continue
        for g in ("ood", "id"):
            sub = both[both.group == g]
            for m in ("ret", "crashed", "mean_speed"):
                dmean, lo, hi, n = IV._paired(sub, a, b, m, rng)
                rows.append(dict(a=a, b=b, group=g, metric=m, diff=dmean, lo=lo, hi=hi, n_pairs=n))
    pd.DataFrame(rows).to_csv(tab / "risk_intervention_paired.csv", index=False)
    ms = []
    for g in ("ood", "id"):
        for fam in sorted(new.family.unique()):
            for _, r in summ[(summ.family == fam) & (summ.group == g)].iterrows():
                for ref in ("single_shield", "ens_tiered"):
                    c = IV._interp_crash(summ[(summ.family == ref) & (summ.group == g)], r.speed)
                    ms.append(dict(group=g, variant=r.variant, speed=r.speed, crash=r.crash, reference=ref, ref_crash_at_same_speed=c, crash_diff=r.crash - c if not np.isnan(c) else np.nan))
    pd.DataFrame(ms).to_csv(tab / "risk_intervention_matched_speed.csv", index=False)
    print("risk intervention tables written")
