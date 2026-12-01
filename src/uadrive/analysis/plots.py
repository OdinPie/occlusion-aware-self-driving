"""Matplotlib figures (all return the saved path)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
C = {"mi": "#1f77b4", "aleatoric": "#ff7f0e", "total_entropy": "#2ca02c", "action_var": "#9467bd", "value_var": "#8c564b", "ent_single": "#7f7f7f"}


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def signal_vs_occlusion(df: pd.DataFrame, path):
    """df: columns occ_p, signal, mean, lo, hi (one row per signal x level)."""
    fig, axs = plt.subplots(1, 2, figsize=(8, 3))
    for ax, sigs, ttl in ((axs[0], ["mi", "action_var", "value_var"], "epistemic-type signals"), (axs[1], ["aleatoric", "total_entropy", "ent_single"], "entropy-type signals")):
        for s in sigs:
            d = df[df.signal == s].sort_values("occ_p")
            if d.empty:
                continue
            ax.errorbar(d.occ_p, d["mean"], yerr=[d["mean"] - d.lo, d.hi - d["mean"]], marker="o", ms=3, capsize=2, label=s, color=C[s])
        ax.set_xlabel("occlusion probability"); ax.set_title(ttl); ax.legend(frameon=False)
    axs[0].set_ylabel("signal value (shown at each level)")
    return _save(fig, path)


def signal_by_scenario(df: pd.DataFrame, path, signal="mi"):
    d = df[df.signal == signal].sort_values("mean")
    fig, ax = plt.subplots(figsize=(6, 3))
    col = ["#d62728" if g == "ood" else "#1f77b4" for g in d.group]
    ax.barh(d.scenario, d["mean"], xerr=[d["mean"] - d.lo, d.hi - d["mean"]], color=col, capsize=2)
    ax.set_xlabel(f"mean {signal} (blue = in-distribution, red = OOD)")
    return _save(fig, path)


def auroc_bars(tab: pd.DataFrame, path, label="y_collision"):
    t = tab[(tab.label == label) & (tab.scope.isin(["ID", "OOD"]))]
    sigs = list(dict.fromkeys(t.signal))
    fig, ax = plt.subplots(figsize=(8, 3.2))
    w = 0.38
    for k, scope in enumerate(["ID", "OOD"]):
        d = t[t.scope == scope].set_index("signal").reindex(sigs)
        ax.bar(np.arange(len(sigs)) + (k - 0.5) * w, d.auroc, w, yerr=[d.auroc - d.lo, d.hi - d.auroc], capsize=2, label=scope)
    ax.axhline(0.5, color="k", lw=0.8, ls="--")
    ax.set_xticks(range(len(sigs))); ax.set_xticklabels(sigs, rotation=30, ha="right")
    ax.set_ylabel(f"AUROC ({label})"); ax.set_ylim(0.3, 1.0); ax.legend(frameon=False)
    return _save(fig, path)


def incremental(tab: pd.DataFrame, path):
    fig, axs = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
    for ax, base in zip(axs, ["A", "B"]):
        d = tab[tab.base == base].sort_values("delta")
        ax.errorbar(d.delta, range(len(d)), xerr=[d.delta - d.lo, d.hi - d.delta], fmt="o", capsize=3)
        ax.set_yticks(range(len(d))); ax.set_yticklabels(d.signal)
        ax.axvline(0, color="k", lw=0.8, ls="--")
        ax.set_title("over agent-observable controls (A)" if base == "A" else "over A + true occlusion (B)")
        ax.set_xlabel("change in AUROC when adding the signal")
    return _save(fig, path)


def calibration(rel: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    for name, d in rel.groupby("model"):
        ax.plot(d.pred, d.obs, marker="o", ms=3, label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("predicted failure probability"); ax.set_ylabel("observed frequency"); ax.legend(frameon=False, fontsize=7)
    return _save(fig, path)


def risk_coverage(rc: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(4, 3.2))
    for name, d in rc.groupby("signal"):
        ax.plot(d.coverage, d.failure_rate, marker="o", ms=3, label=name)
    ax.set_xlabel("coverage (lowest-uncertainty fraction kept)"); ax.set_ylabel("failure rate among kept"); ax.legend(frameon=False, fontsize=7)
    return _save(fig, path)


def pareto(tab: pd.DataFrame, path, group):
    d = tab[tab.group == group]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for fam, g in d.groupby("family"):
        g = g.sort_values("speed")
        ax.plot(g.speed, g.crash, marker="o", ms=4, lw=1.2 if len(g) > 1 else 0, label=fam)
    ax.set_xlabel("mean speed (m/s)"); ax.set_ylabel("collision rate"); ax.set_title(f"safety vs efficiency ({group})")
    ax.legend(frameon=False, fontsize=7)
    return _save(fig, path)


def delta_mi_hist(df: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(4.4, 3))
    bins = np.linspace(min(df.d_mi_wait.min(), df.d_mi_proceed.min()), max(df.d_mi_wait.max(), df.d_mi_proceed.max()), 20)
    ax.hist(df.d_mi_wait.dropna(), bins, alpha=0.6, label="wait (brake)")
    ax.hist(df.d_mi_proceed.dropna(), bins, alpha=0.6, label="proceed (policy)")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("change in epistemic MI after the window"); ax.legend(frameon=False)
    return _save(fig, path)
