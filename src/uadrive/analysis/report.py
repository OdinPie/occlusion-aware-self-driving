"""Assemble results/<run>/REPORT.md from the tables, with explicit hypothesis verdicts."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import results_dir


def md(df: pd.DataFrame, fmt="{:.3f}") -> str:
    if df is None or df.empty:
        return "_(no data)_\n"
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out) + "\n"


def _read(p):
    try:
        return pd.read_csv(p) if p.exists() else pd.DataFrame()
    except pd.errors.EmptyDataError:  # a stage skipped for lack of data wrote an empty table
        return pd.DataFrame()


def _ci(r):
    return f"{r['delta']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"


def make_report(cfg):
    tab, data = results_dir(cfg, "tables"), results_dir(cfg, "data")
    eps = _read(data / "validity_episodes.csv")
    auc, inc, trk = _read(tab / "auroc.csv"), _read(tab / "incremental_auroc.csv"), _read(tab / "tracking.csv")
    iv_sum, iv_pair, iv_ms = _read(tab / "intervention_summary.csv"), _read(tab / "intervention_paired.csv"), _read(tab / "intervention_matched_speed.csv")
    red_s, red_p = _read(tab / "reducible_summary.csv"), _read(tab / "reducible_prediction.csv")
    t, ev = cfg["training"], cfg["evaluation"]
    L = [f"# Results: run `{cfg['name']}`\n",
         f"Ensembles: {t['n_ensembles']} x {t['members_per_ensemble']} PPO members, {t['total_timesteps']} steps each. "
         f"Evaluation: {ev['episodes_per_condition']} episodes per condition (validity), failure horizon {ev['failure_horizon']} s.\n"]
    if cfg["name"] in ("smoke", "quick"):
        L.append("> **Scale warning.** This run uses a reduced budget. Treat every number below as a pipeline check, not a finding; "
                 "rerun with `configs/default.yaml` before reporting anything.\n")

    if not eps.empty:
        g = eps.groupby("scenario").agg(crash=("crashed", "mean"), speed=("mean_speed", "mean"), near_miss=("near_miss", "mean"), episodes=("crashed", "size")).reset_index()
        L += ["## Behaviour of the pass-through ensemble\n", md(g)]

    # ---- RQ1
    L.append("## RQ1: does the epistemic signal predict failure beyond what is already known?\n")
    if not auc.empty:
        a = auc[(auc.label == "y_collision") & auc.scope.isin(["ALL", "ID", "OOD"]) & auc.signal.isin(["mi", "aleatoric", "ent_single", "value_var", "occ_p", "neg_ttc_obs"])]
        L += ["AUROC for collision within the horizon (95% episode-cluster bootstrap CI):\n", md(a[["scope", "signal", "auroc", "lo", "hi", "n", "n_pos"]])]
    if not inc.empty:
        L += ["Change in AUROC when a signal is added to logistic regressions on agent-observable controls (A) or A + true occlusion (B), grouped cross-validation:\n", md(inc[["base", "signal", "auroc_base", "auroc_with", "delta", "lo", "hi"]])]
        m = inc[inc.signal == "mi"].set_index("base")
        if {"A", "B"} <= set(m.index):
            ga, gb = m.loc["A", "lo"] > 0, m.loc["B", "lo"] > 0
            verdict = ("**H1 supported**: the epistemic MI adds predictive information beyond both control sets." if ga and gb else
                       "**H1 partly supported**: MI adds information over agent-observable controls (A) but not once true occlusion is known (B), so it may be a proxy for occlusion." if ga else
                       "**H1 not supported at this scale**: the CI for the AUROC gain of MI includes zero or is negative.")
            L.append(f"MI over A: {_ci(m.loc['A'])}; over B: {_ci(m.loc['B'])}.  {verdict}\n")

    # ---- RQ2
    L.append("## RQ2: does it track occlusion, distribution shift, or neither?\n")
    if not trk.empty:
        L += [md(trk[trk.signal.isin(["mi", "aleatoric", "ent_single"])][["question", "signal", "scenario", "statistic", "value", "lo", "hi"]])]
        occ = trk[(trk.question == "occlusion") & (trk.signal == "mi")]
        shift = trk[(trk.question == "distribution_shift") & (trk.signal == "mi")]
        if len(occ) and len(shift):
            rho, n_up, n = float(occ.value.iloc[0]), int((shift.lo > 0.5).sum()), len(shift)
            L.append(f"MI vs occlusion: Spearman rho = {rho:+.2f}. MI separates OOD from ID (CI above 0.5) in {n_up} of {n} shift scenarios. "
                     + ("**H2 pattern observed**: MI follows distribution shift more than occlusion.\n" if n_up >= n / 2 and abs(rho) < 0.3 else
                        "MI follows occlusion at least as much as shift.\n" if abs(rho) >= 0.3 else "Neither association is strong.\n"))

    # ---- RQ3
    L.append("## RQ3: does acting on uncertainty help?\n")
    if not iv_sum.empty:
        sel = iv_sum[iv_sum.group == "ood"].sort_values("ret", ascending=False).head(12)
        L += ["Best OOD operating points by mean return (return rewards speed, penalises collisions):\n", md(sel[["variant", "crash", "speed", "ret", "unnec_brake", "intervention", "n"]])]
    if not iv_pair.empty:
        p = iv_pair[(iv_pair.group == "ood") & (iv_pair.metric == "ret")]
        L += ["Paired differences in return on OOD scenarios (a - b), operating points selected on ID:\n", md(p[["a", "b", "diff", "lo", "hi", "n_pairs"]])]
        r = p[(p.a.str.startswith("ens_tiered_q")) & (p.b.str.startswith("single_shield"))]
        if len(r):
            r = r.iloc[0]
            L.append("**H3**: " + ("uncertainty-tiered ensemble beats the TTC shield on OOD return (CI above 0).\n" if r.lo > 0 else
                                   "the TTC shield is at least as good as the tiered ensemble on OOD return (CI below 0).\n" if r.hi < 0 else
                                   "no reliable difference between the tiered ensemble and the TTC shield on OOD return.\n"))
    if not iv_ms.empty:
        L += ["Collision rate relative to the single-policy TTC shield at matched mean speed (negative = safer at the same speed):\n", md(iv_ms[(iv_ms.group == "ood") & (iv_ms.reference == "single_shield")].dropna(subset=["crash_diff"])[["variant", "speed", "crash", "ref_crash_at_same_speed", "crash_diff"]])]

    # ---- RQ4
    L.append("## RQ4: is high uncertainty reducible by waiting?\n")
    if not red_s.empty:
        L += [md(red_s), "Which signals predict that a high-uncertainty state resolves after waiting (AUROC):\n", md(red_p)]

    L.append("## Figures\n")
    for f in sorted((results_dir(cfg, "figures")).glob("*.png")):
        L.append(f"![{f.stem}](figures/{f.name})\n")
    (results_dir(cfg) / "REPORT.md").write_text("\n".join(L))
    print(f"wrote {results_dir(cfg) / 'REPORT.md'}")
