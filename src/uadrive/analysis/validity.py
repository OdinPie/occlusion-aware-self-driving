"""RQ1 / RQ2: is the ensemble's epistemic signal informative, and about what?

Inputs  : results/<run>/data/validity_steps.csv.gz  (stage `collect`)
Outputs : results/<run>/tables/*.csv and results/<run>/figures/*.png
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..config import results_dir
from . import plots

SIGNALS = ["mi", "aleatoric", "total_entropy", "action_var", "value_var", "ent_single"]
LABELS = ["y_collision", "y_risk"]
CONTROL_SIGNALS = {"occ_p": "occ_p", "n_hidden": "n_hidden", "neg_ttc_obs": "neg_ttc_obs"}  # reference predictors
FEATS_A = ["ego_speed", "n_visible", "ttc_obs_c", "ttc_inv"]
FEATS_B = FEATS_A + ["occ_p", "n_hidden"]
B_BOOT = 150


def _auc(y, s):
    y = np.asarray(y)
    return np.nan if y.min() == y.max() else float(roc_auc_score(y, s))


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ttc_obs_c"] = df.ttc_obs.clip(upper=10.0)
    df["ttc_inv"] = 1.0 / (df.ttc_obs_c + 0.5)
    df["neg_ttc_obs"] = -df.ttc_obs_c
    df["ekey"] = df.ensemble.astype(str) + "|" + df.scenario + "|" + df.episode.astype(str)
    df["gkey"] = df.scenario + "|" + df.episode.astype(str)  # same traffic seed across ensembles
    return df


class _Clusters:
    def __init__(self, keys):
        self.uniq, inv = np.unique(keys, return_inverse=True)
        self.idx = [np.where(inv == i)[0] for i in range(len(self.uniq))]

    def resample(self, rng):
        pick = rng.integers(0, len(self.uniq), len(self.uniq))
        return np.concatenate([self.idx[k] for k in pick])


def auroc_table(df, rng):
    rows = []
    scopes = {"ALL": df, "ID": df[df.group == "id"], "OOD": df[df.group == "ood"]}
    scopes.update({s: d for s, d in df.groupby("scenario")})
    for scope, d in scopes.items():
        cl = _Clusters(d.ekey.values) if scope in ("ALL", "ID", "OOD") else None
        for label in LABELS:
            y = d[label].values
            for sig in SIGNALS + list(CONTROL_SIGNALS):
                if sig not in d:
                    continue
                s = d[sig].values
                p = _auc(y, s)
                lo = hi = np.nan
                if cl is not None and not np.isnan(p):
                    b = [_auc(y[ii], s[ii]) for ii in (cl.resample(rng) for _ in range(B_BOOT))]
                    lo, hi = np.nanpercentile(b, [2.5, 97.5])
                rows.append(dict(scope=scope, label=label, signal=sig, auroc=p, lo=lo, hi=hi, n=len(d), n_pos=int(y.sum())))
    return pd.DataFrame(rows)


def _oof(X, y, groups, n_splits=5):
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits).split(X, y, groups):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        m.fit(X[tr], y[tr])
        pred[te] = m.predict_proba(X[te])[:, 1]
    return pred


def ece(y, p, bins=10):
    q = pd.qcut(p, bins, duplicates="drop")
    g = pd.DataFrame(dict(y=y, p=p, q=q)).groupby("q", observed=True).agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float((g.n * (g.y - g.p).abs()).sum() / g.n.sum()), g.rename(columns=dict(y="obs", p="pred")).reset_index(drop=True)


def incremental_table(df, rng, label="y_collision"):
    """Does a signal improve failure prediction over what is already known? (RQ1)"""
    y = df[label].values
    if y.sum() < 30:
        print("  too few positives for the incremental test")
        return pd.DataFrame(), pd.DataFrame()
    groups = df.gkey.values
    cl = _Clusters(df.ekey.values)
    base = {"A": _oof(df[FEATS_A].values, y, groups), "B": _oof(df[FEATS_B].values, y, groups)}
    rows, rel_rows = [], []
    for bname, feats in (("A", FEATS_A), ("B", FEATS_B)):
        for sig in SIGNALS:
            p_new = _oof(df[feats + [sig]].values, y, groups)
            d = _auc(y, p_new) - _auc(y, base[bname])
            boots = []
            for _ in range(B_BOOT):
                ii = cl.resample(rng)
                boots.append(_auc(y[ii], p_new[ii]) - _auc(y[ii], base[bname][ii]))
            lo, hi = np.nanpercentile(boots, [2.5, 97.5])
            e0, _ = ece(y, base[bname])
            e1, rel = ece(y, p_new)
            rows.append(dict(base=bname, signal=sig, auroc_base=_auc(y, base[bname]), auroc_with=_auc(y, p_new), delta=d, lo=lo, hi=hi, ece_base=e0, ece_with=e1))
            if bname == "B" and sig == "mi":
                rel_rows.append(rel.assign(model="B + mi"))
                rel_rows.append(ece(y, base["B"])[1].assign(model="B only"))
    return pd.DataFrame(rows), (pd.concat(rel_rows) if rel_rows else pd.DataFrame())


def risk_coverage(df, label="y_collision", rng=None):
    rng = rng or np.random.default_rng(0)
    out = []
    for name, s in (("mi", df.mi.values), ("ent_single", df.ent_single.values), ("occ_p (oracle)", df.occ_p.values), ("random", rng.random(len(df)))):
        order = np.argsort(s, kind="stable")
        y = df[label].values[order]
        for c in np.linspace(0.1, 1.0, 10):
            k = max(1, int(c * len(y)))
            out.append(dict(signal=name, coverage=float(c), failure_rate=float(y[:k].mean())))
    return pd.DataFrame(out)


def scenario_means(df, rng):
    """Mean of each signal per scenario with an episode-level bootstrap CI."""
    rows = []
    for (sc, grp), d in df.groupby(["scenario", "group"]):
        ep = d.groupby("ekey")[SIGNALS].mean()
        for sig in SIGNALS:
            v = ep[sig].values
            b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B_BOOT)]
            rows.append(dict(scenario=sc, group=grp, signal=sig, mean=float(v.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), occ_p=float(d.occ_p.mean())))
    return pd.DataFrame(rows)


def tracking_table(df, rng):
    """RQ2: does the signal follow occlusion, or distribution shift?"""
    rows = []
    idr = df[(df.group == "id") | (df.scenario == "occ_extreme")]
    for sig in SIGNALS:
        rho = []
        for e, d in idr.groupby("ensemble"):
            r = spearmanr(d.occ_p, d[sig]).correlation
            if not np.isnan(r):
                rho.append(r)
        rows.append(dict(question="occlusion", signal=sig, scenario="(ID levels + 0.8)", statistic="spearman_rho_with_occ_p", value=float(np.mean(rho)) if rho else np.nan, lo=float(np.min(rho)) if rho else np.nan, hi=float(np.max(rho)) if rho else np.nan))
    ref = df[(df.group == "id") & df.occ_p.between(0.2, 0.4)]
    cl_ref = _Clusters(ref.ekey.values)
    for sc, d in df[df.group == "ood"].groupby("scenario"):
        if d.occ_p.mean() > 0.7:  # occ_extreme is an occlusion shift: compare against the 0.6 level
            r = df[(df.group == "id") & (df.occ_p > 0.55)]
        else:
            r = ref
        both = pd.concat([r.assign(_o=0), d.assign(_o=1)])
        cl = _Clusters(both.ekey.values)
        for sig in SIGNALS:
            p = _auc(both._o.values, both[sig].values)
            b = [_auc(both._o.values[ii], both[sig].values[ii]) for ii in (cl.resample(rng) for _ in range(B_BOOT))]
            lo, hi = np.nanpercentile(b, [2.5, 97.5])
            rows.append(dict(question="distribution_shift", signal=sig, scenario=sc, statistic="auroc_ood_vs_id", value=p, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def run_validity(cfg):
    data, tab, fig = results_dir(cfg, "data"), results_dir(cfg, "tables"), results_dir(cfg, "figures")
    df = prepare(pd.read_csv(data / "validity_steps.csv.gz"))
    rng = np.random.default_rng(cfg["seed"])
    print(f"{len(df)} decision steps, collisions within horizon: {df.y_collision.mean():.3f}, risk: {df.y_risk.mean():.3f}")

    auc = auroc_table(df, rng)
    auc.to_csv(tab / "auroc.csv", index=False)
    inc, rel = incremental_table(df, rng)
    inc.to_csv(tab / "incremental_auroc.csv", index=False)
    rc = risk_coverage(df)
    rc.to_csv(tab / "risk_coverage.csv", index=False)
    sm = scenario_means(df, rng)
    sm.to_csv(tab / "signal_by_scenario.csv", index=False)
    trk = tracking_table(df, rng)
    trk.to_csv(tab / "tracking.csv", index=False)

    occ_rows = []
    for (lvl, sig), d in sm[sm.scenario.str.startswith("id_p") | (sm.scenario == "occ_extreme")].groupby(["occ_p", "signal"]):
        occ_rows.append(dict(occ_p=round(lvl, 2), signal=sig, mean=d["mean"].iloc[0], lo=d.lo.iloc[0], hi=d.hi.iloc[0]))
    plots.signal_vs_occlusion(pd.DataFrame(occ_rows), fig / "rq2_signal_vs_occlusion.png")
    plots.signal_by_scenario(sm, fig / "rq2_signal_by_scenario.png", "mi")
    plots.auroc_bars(auc[auc.signal.isin(SIGNALS)], fig / "rq1_auroc_by_signal.png")
    if len(inc):
        plots.incremental(inc, fig / "rq1_incremental_auroc.png")
        plots.calibration(rel, fig / "rq1_calibration.png")
    plots.risk_coverage(rc, fig / "rq1_risk_coverage.png")
    print("validity tables + figures written")
