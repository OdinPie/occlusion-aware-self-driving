"""Interactive demo: run the same traffic scenario with different agents and watch what each one knows.

    streamlit run demo/app.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from uadrive.demo_support import DENSITY, make_agents, make_scenario, available_runs, rollout
from uadrive.envs.uadrive_env import ACTIONS

st.set_page_config(page_title="Occluded merge lab", layout="wide")

runs = available_runs()
st.title("Occluded merge lab")
st.caption("A vehicle on the main road, traffic merging from the ramp, and an agent that cannot see every vehicle. "
           "The agent's vehicle is green. Red dashed boxes mark vehicles hidden from it; the simulator still knows where they are. Amber dashed boxes show where the belief-based agent thinks a vehicle it lost sight of is now.")
if not runs:
    st.error("No trained models found. Train some first:  `python -m uadrive.cli train --config configs/quick.yaml`")
    st.stop()


@st.cache_resource(show_spinner="Loading agents")
def load(run, e):
    return make_agents(run, e)


# ------------------------------------------------------------------ controls
with st.sidebar:
    st.header("Scenario")
    run = st.selectbox("Trained run", runs, index=len(runs) - 1)
    ens_id = st.number_input("Ensemble replicate", 0, 9, 0)
    density = st.slider("Traffic density", 1, 5, 3, help="Number of surrounding vehicles on the main road / ramp: " + ", ".join(f"{k}: {v[0]}+{v[1]}" for k, v in DENSITY.items()))
    occlusion = st.slider("Occlusion", 0.0, 0.9, 0.4, 0.05, help="Probability that any given vehicle is hidden from the agent at a given moment.")
    behaviour = st.selectbox("Other drivers", ["Normal", "Aggressive", "Cut-in"])
    los = st.checkbox("Line-of-sight occlusion", help="Vehicles are also hidden when another vehicle blocks the view (not seen in training).")
    if "seed" not in st.session_state:
        st.session_state.seed = 7
    c1, c2 = st.columns([2, 1])
    st.session_state.seed = c1.number_input("Traffic seed", 0, 10**6, st.session_state.seed)
    if c2.button("New seed"):
        st.session_state.seed = int(np.random.randint(0, 10**6))
        st.rerun()
    st.header("Agents")
    ens, agents, (t1, t2) = load(run, int(ens_id))
    chosen = st.multiselect("Compare (same traffic for each)", list(agents), default=["TTC shield only", "Belief-based braking"], max_selections=3)
    st.header("Playback")
    fps = st.slider("Simulation speed (steps per second)", 0.5, 6.0, 2.0, 0.5)
    run_btn = st.button("Run scenario", type="primary", width="stretch")

tab_sim, tab_dash = st.tabs(["Simulation", "Results dashboard"])
st.sidebar.caption("© 2026 Maliha Tabassum · MIT License")

# ------------------------------------------------------------------ simulation
with tab_sim:
    if run_btn or "results" not in st.session_state:
        sc = make_scenario(density, occlusion, behaviour, los)
        with st.spinner("Simulating"):
            st.session_state.results = {n: rollout(agents[n], ens, sc, int(st.session_state.seed)) for n in (chosen or list(agents)[:1])}
    res = st.session_state.results
    n_steps = min(len(r["rows"]) for r in res.values())
    c_play, c_slider = st.columns([1, 5])
    play = c_play.button("Play", width="stretch")
    step = c_slider.slider("Step (1 step = 1 second)", 0, n_steps - 1, 0, label_visibility="collapsed")
    cols = st.columns(len(res))
    slots = {n: dict(head=col.container(), img=col.empty(), m=col.empty(), probs=col.empty(), tl=col.empty()) for (n, _), col in zip(res.items(), cols)}

    def show(t):
        for name, r in res.items():
            s, row = slots[name], r["rows"][min(t, len(r["rows"]) - 1)]
            ended = " — collision" if (r["crashed"] and t >= len(r["rows"]) - 1) else ""
            s["head"].markdown(f"**{name}**{ended}")
            s["img"].image(r["frames"][min(t, len(r["frames"]) - 1)], width="stretch")
            with s["m"].container():
                a, b, c = st.columns(3)
                a.metric("Speed", f"{row['speed']:.0f} km/h")
                b.metric("Epistemic MI", f"{row['mi']:.3f}" if not np.isnan(row["mi"]) else "n/a")
                c.metric("Action", row["action"].replace("_", " ").title() + (" (override)" if row["intervened"] else ""))
                if not np.isnan(row["p_hat"]):
                    d1, d2, d3 = st.columns(3)
                    d1.metric("Estimated occlusion", f"{row['p_hat']:.2f}", f"true {row['true_occ']:.2f}", delta_color="off")
                    d2.metric("Believed hidden vehicles", int(row["n_lost"]))
                    d3.metric("Speed cap", "none" if np.isnan(row["cap_kmh"]) else f"{row['cap_kmh']:.0f} km/h")
            P = np.array(row["probs"])
            pdf = pd.DataFrame([dict(member=f"m{i}", action=ACTIONS[j].replace("_", " ").title(), p=float(P[i, j])) for i in range(P.shape[0]) for j in range(P.shape[1])])
            s["probs"].altair_chart(alt.Chart(pdf).mark_bar().encode(x=alt.X("action:N", title=None, sort=None), xOffset="member:N", y=alt.Y("p:Q", scale=alt.Scale(domain=[0, 1]), title="probability"), color=alt.Color("member:N", legend=None)).properties(height=140, title="What each ensemble member would do"), width="stretch")
            tdf = pd.DataFrame(r["rows"])
            vline = alt.Chart(pd.DataFrame(dict(t=[row["t"]]))).mark_rule(color="#d62728").encode(x="t:Q")
            if not np.isnan(row["p_hat"]):  # belief agent: its occlusion estimate against the truth
                est = alt.Chart(tdf).mark_line().encode(x=alt.X("t:Q", title="step"), y=alt.Y("p_hat:Q", title="estimated occlusion", scale=alt.Scale(domain=[0, 1])))
                truth = alt.Chart(pd.DataFrame(dict(y=[row["true_occ"]]))).mark_rule(color="#2ca02c", strokeDash=[4, 4]).encode(y="y:Q")
                s["tl"].altair_chart((est + truth + vline).properties(height=110, title="Estimated occlusion (green dashed: true level)"), width="stretch")
            else:
                line = alt.Chart(tdf).mark_line().encode(x=alt.X("t:Q", title="step"), y=alt.Y("mi:Q", title="epistemic MI"))
                s["tl"].altair_chart((line + vline).properties(height=110), width="stretch")

    show(step)
    if play:
        for t in range(step, n_steps):
            show(t)
            time.sleep(1.0 / fps)
    st.caption(f"Tier thresholds (from validation rollouts): no acceleration above MI {t1:.3f}, brake above {t2:.3f}.")
    summ = pd.DataFrame([dict(agent=n, outcome="collision" if r["crashed"] else "no collision", mean_speed_kmh=round(r["mean_speed"] * 3.6)) for n, r in res.items()])
    st.dataframe(summ, hide_index=True, width="stretch")

# ------------------------------------------------------------------ dashboard
with tab_dash:
    tab_dir = ROOT / "results" / run / "tables"
    data_dir = ROOT / "results" / run / "data"
    if not tab_dir.exists():
        st.info("No analysis results for this run yet. Run `python -m uadrive.cli all --config configs/<run>.yaml`.")
    else:
        rd = lambda p: pd.read_csv(p) if p.exists() else pd.DataFrame()
        st.subheader("Safety versus efficiency")
        summ = rd(tab_dir / "intervention_summary.csv")
        if not summ.empty:
            g = st.radio("Scenarios", ["id", "ood"], horizontal=True, format_func=lambda x: "In-distribution" if x == "id" else "Out-of-distribution")
            d = summ[summ.group == g]
            st.altair_chart(alt.Chart(d).mark_point(filled=True, size=70).encode(x=alt.X("speed:Q", title="mean speed (m/s)", scale=alt.Scale(zero=False)), y=alt.Y("crash:Q", title="collision rate"), color="family:N", tooltip=["variant", "crash", "speed", "ret", "unnec_brake"]).properties(height=320), width="stretch")
        st.subheader("Belief-based braking versus the time-to-collision shield")
        bsum = rd(tab_dir / "belief_summary.csv")
        if not bsum.empty:
            g2 = st.radio("Scenarios ", ["id", "ood"], horizontal=True, key="belief_group", format_func=lambda x: "In-distribution" if x == "id" else "Out-of-distribution")
            fams = ["single_shield", "belief_full", "belief_nolost", "belief_nocap", "belief_visible", "ens_mean", "single"]
            bd = bsum[(bsum.group == g2) & bsum.family.isin(fams) & (bsum.param.isin([0.0]) | (bsum.family.str.startswith("belief")) | (bsum.family == "single_shield"))]
            st.altair_chart(alt.Chart(bd).mark_point(filled=True, size=70).encode(x=alt.X("speed:Q", title="mean speed (m/s)", scale=alt.Scale(zero=False)), y=alt.Y("crash:Q", title="collision rate"), color="family:N", tooltip=["variant", "crash", "speed", "ret"]).properties(height=300), width="stretch")
            st.caption("belief_full: memory of lost vehicles plus an occlusion-dependent speed cap. belief_visible has neither and should match the plain shield. Plain-shield points near 11.8 m/s are shields that brake almost constantly.")
        est = rd(tab_dir / "belief_occlusion_estimate.csv")
        if not est.empty:
            st.markdown("**How well the agent knows what it cannot see**: its online estimate of the occlusion level against the true level")
            diag = pd.DataFrame(dict(true_occ_p=[0, 0.8], mean_p_hat=[0, 0.8]))
            st.altair_chart((alt.Chart(est).mark_line(point=True).encode(x=alt.X("true_occ_p:Q", title="true occlusion level"), y=alt.Y("mean_p_hat:Q", title="agent's estimate")) + alt.Chart(diag).mark_line(color="gray", strokeDash=[4, 4]).encode(x="true_occ_p:Q", y="mean_p_hat:Q")).properties(height=260), width="stretch")
        st.subheader("Collision rate as occlusion rises")
        bysc = rd(tab_dir / "intervention_by_scenario.csv")
        if not bysc.empty:
            o = bysc[bysc.scenario.str.startswith("id_p") | (bysc.scenario == "occ_extreme")].copy()
            o["occlusion"] = o.scenario.map(lambda s: 0.8 if s == "occ_extreme" else int(s[4:]) / 100)
            keep = st.multiselect("Variants", sorted(o.variant.unique()), default=[v for v in ("ens_mean", "single", "ppo_full_obs", "always_slow") if v in set(o.variant)])
            st.altair_chart(alt.Chart(o[o.variant.isin(keep)]).mark_line(point=True).encode(x="occlusion:Q", y=alt.Y("crash:Q", title="collision rate"), color="variant:N").properties(height=280), width="stretch")
        st.subheader("Does uncertainty predict collisions?")
        vs = data_dir / "validity_steps.csv.gz"
        if vs.exists():
            v = pd.read_csv(vs, usecols=["mi", "ent_single", "y_collision", "group"])
            sig = st.radio("Signal", ["mi", "ent_single"], horizontal=True, format_func=lambda s: "Ensemble epistemic MI" if s == "mi" else "Single-policy entropy")
            v["bin"] = pd.qcut(v[sig].rank(method="first"), 10, labels=False)
            b = v.groupby(["bin", "group"]).agg(rate=("y_collision", "mean"), mean_signal=(sig, "mean")).reset_index()
            st.altair_chart(alt.Chart(b).mark_line(point=True).encode(x=alt.X("bin:O", title="uncertainty decile (low to high)"), y=alt.Y("rate:Q", title="collision within 3 s"), color="group:N").properties(height=260), width="stretch")
        inc = rd(tab_dir / "incremental_auroc.csv")
        if not inc.empty:
            st.markdown("**Added predictive value of each signal** (change in AUROC; A = agent-observable controls, B = A plus true occlusion)")
            st.dataframe(inc[["base", "signal", "delta", "lo", "hi"]].round(3), hide_index=True, width="stretch")
        st.subheader("Uncertainty before and after waiting")
        fk = rd(data_dir / "reducible_forks.csv")
        if not fk.empty:
            long = pd.concat([fk.assign(branch="wait", mi_after=fk.mi_wait), fk.assign(branch="proceed", mi_after=fk.mi_proceed)]).dropna(subset=["mi_after"])
            diag = pd.DataFrame(dict(x=[0, fk.mi0.max()], y=[0, fk.mi0.max()]))
            st.altair_chart((alt.Chart(long).mark_circle(opacity=0.6).encode(x=alt.X("mi0:Q", title="MI before"), y=alt.Y("mi_after:Q", title="MI after 2 steps"), color="branch:N") + alt.Chart(diag).mark_line(color="gray", strokeDash=[4, 4]).encode(x="x:Q", y="y:Q")).properties(height=300), width="stretch")
            st.caption("Points below the dashed line: uncertainty fell. Compare braking (wait) with letting the policy continue (proceed).")
        rep = ROOT / "results" / run / "REPORT.md"
        if rep.exists():
            with st.expander("Full written report"):
                st.markdown(rep.read_text().replace("figures/", f"app/static/{run}/figures/"))
