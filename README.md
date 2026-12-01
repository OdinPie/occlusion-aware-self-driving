# Occlusion-Aware Self-Driving Agent: Belief-Based Braking in a Highway Merge Simulator

A simulated highway merge in which the driving agent cannot see every vehicle (`highway-env`). The project asks how well learned drivers cope with hidden vehicles, whether ensemble disagreement tells them when they are blind, and whether an agent that explicitly reasons about what it cannot see (a **belief-based** braking agent) drives more safely than a plain time-to-collision (TTC) shield. It runs on a laptop CPU and ships with an interactive demo.

The protocol (`docs/protocol.md`) fixes the splits, labels, baselines and statistics before any run.

## Quick start

```bash
pip install -r requirements.txt && pip install -e .
python -m pytest -q              
python -m uadrive.cli train --config configs/quick.yaml  # 22 unit tests, about a minute
```

Training is the slow step: `configs/quick.yaml` takes a few hours on one CPU core, `configs/default.yaml` (the full protocol) roughly a day on a laptop (`--jobs N` parallelises training).

```bash
python -m uadrive.cli train          --config configs/default.yaml --jobs 4
python -m uadrive.cli collect        --config configs/default.yaml   # signals + ground-truth failure labels
python -m uadrive.cli validity       --config configs/default.yaml   # RQ1, RQ2
python -m uadrive.cli intervene      --config configs/default.yaml   # RQ3
python -m uadrive.cli reducible      --config configs/default.yaml   # RQ4
python -m uadrive.cli belief         --config configs/default.yaml   # RQ5: belief-based braking vs shields
python -m uadrive.cli report         --config configs/default.yaml   # results/default/REPORT.md
# supervised risk-ensemble comparison (needs train + collect first)
python -m uadrive.cli risk-collect   --config configs/default.yaml
python -m uadrive.cli risk-analyse   --config configs/default.yaml
python -m uadrive.cli risk-intervene --config configs/default.yaml
```

`all` runs the first six stages (not `belief` or `risk-*`). Every stage skips work that is already on disk, so runs can be interrupted and resumed. `belief` needs `intervene` to have run first, because it compares against those results.

## Interactive demo

```bash
python -m streamlit run demo/app.py            # http://localhost:8501; needs a trained run under models/
```

Sidebar controls: traffic density, occlusion level, other drivers (normal / aggressive / cut-in), optional line-of-sight occlusion, traffic seed, playback speed, and up to three agents to compare on **identical traffic**. Agents: single PPO, ensemble, ensemble with uncertainty tiers, ensemble with tiers and a TTC shield, TTC shield only, belief-based braking, always slow, and a full-observation policy.

On the road view the agent's vehicle is green, red dashed boxes mark vehicles hidden from it, and amber dashed boxes show where the belief-based agent thinks a vehicle it lost sight of is now. Each column also shows speed, action (with overrides), and either the ensemble's epistemic uncertainty or, for the belief agent, its estimated occlusion level against the true level, the number of vehicles it believes are hidden, and its current speed cap. The dashboard tab (needs analysis results) shows safety versus speed for the shields and the belief agent, the agent's occlusion estimate against the truth, collision rate versus occlusion, how well uncertainty predicts collisions, and uncertainty before and after waiting.

## Repository layout

```
configs/            quick / default experiment configs (the single source of truth for budgets)
docs/               protocol.md (pre-specified methodology)
src/uadrive/
  envs/             dense_merge.py (scenario), uadrive_env.py (partial observability), scenarios.py (train + OOD splits), geometry.py (TTC)
  agents/           ensemble.py (numpy inference), uncertainty.py (MI / aleatoric / variance), rules.py (tiers, pessimism, shields, baselines), belief.py (lost-vehicle tracker + belief-based braking)
  training/         train.py (PPO members, full-obs reference, LSTM baseline)
  evaluation/       rollout.py (episodes + failure labels), collect.py (validity data)
  analysis/         validity.py (RQ1/2), intervention.py (RQ3), reducible.py (RQ4), belief.py (RQ5), risk_model.py (supervised risk ensemble), report.py, plots.py
  demo_support.py   agents, rendering and rollouts for the demo
  cli.py            stage runner
demo/               Streamlit app (interactive scenario controls + results dashboard)
tests/              geometry, uncertainty identities, env, rules, belief tracker, numpy-vs-torch policy equivalence
(models/ and results/ are created by the pipeline and are git-ignored)
```

Created when you run the pipeline: `models/<run>/ens{e}/m{k}.{zip,npz}`, `models/<run>/{full,lstm,risk}/`, and `results/<run>/{data,tables,figures}/` plus `REPORT.md`.

## What the system is

* **Scenario.** The ego drives the right lane of a two-lane road while vehicles merge from a ramp (highway-env `merge`), with controllable density, driver aggressiveness, speeds and cut-ins. The reward is progress-oriented with a collision penalty; the ego can brake to 10 m/s.
* **Partial observability.** The simulator keeps the true state. The agent sees only vehicles inside a 150 m sensor range that survive temporally persistent random dropout (probability `occ_p`), optional line-of-sight blocking, and position/velocity noise. A hidden vehicle is *absent* from the observation, so "nobody there" and "somebody hidden" look identical.
* **Uncertainty.** Five (default) PPO members trained from different seeds. Signals: epistemic mutual information (entropy decomposition), aleatoric entropy, action-probability variance, value variance, and a single-policy entropy baseline. Note that generalised Jensen-Shannon divergence over members *is* the MI term, so they are one signal, not two.
* **Belief-based braking.** An agent-side tracker (uses only the observation) keeps a track for every vehicle it has seen, extrapolates it while hidden with an existence belief that decays over time, and estimates the agent's own occlusion level from the fraction of tracks currently missing. It brakes when a visible vehicle, or a lost one weighted by its belief, implies a short TTC, and in the merge zone it lowers its speed cap as the estimated occlusion rises.
* **Failure labels** come from simulator ground truth: collision (or TTC < 1.5 s) within the next 3 s. Agents never see them.

## Status of results

A quick-scale run (2 ensembles x 3 members, 50k steps, 40 episodes per condition) is a pipeline check, not a finding, and its outputs are not committed. At that scale: ensemble MI did not predict collisions (AUROC 0.44, no gain over observed TTC), did not separate OOD from ID traffic, and a TTC shield matched or beat uncertainty-tiered braking. Policies trained under occlusion collided about 3x less than full-observation policies when vehicles were hidden. Whether this holds with 3x5 ensembles, 200k steps and 200 episodes per condition is what `configs/default.yaml` is for.

### Second approach: supervised risk ensemble

Run on the same quick-scale data (`risk-collect`, `risk-analyse`, `risk-intervene` stages). Bootstrapped MLPs trained on the collision label from the agent's observation (current frame, or current plus two previous frames). Quick-scale outcome: AUROC about 0.56-0.60 in-distribution versus 0.70 for observed TTC alone; a small gain over the agent-observable controls for the current-frame model (+0.011, CI 0.001 to 0.019), none for the history model; ensemble std adds nothing beyond the mean; a risk-threshold shield was clearly worse than the TTC shield on OOD scenarios (return -1.2, CI -1.7 to -0.7). One partial positive: the std (and mean) of the history model separated `dense` traffic (AUROC about 0.72) and extreme occlusion (0.63) from in-distribution traffic, but not the other four shifts. Only 556 positive training steps, so this needs the default-scale rerun before it means anything.

### Third approach: belief-based braking (`uadrive.cli belief`)

An agent-side tracker remembers vehicles it has seen, keeps extrapolating them while hidden (existence belief decays with time since last seen), and estimates its own occlusion level online; in the merge zone the speed cap falls as that estimate rises. Quick-scale results (same policy and traffic seeds for every row):

* The online occlusion estimate tracks the true level (correlation 0.996 over levels 0 to 0.8), but reads low (0.48 at a true 0.8).
* Versus the unmodified policy: 8.8 points fewer collisions in-distribution and 5.9 fewer on unseen traffic (CIs exclude zero).
* Versus the best plain time-to-collision shield (threshold 9 s): 1.9 points fewer collisions on unseen traffic (CI -3.8 to 0.0), 0.6 fewer in-distribution (CI includes 0), at about 0.3 m/s lower speed; return is not significantly different. At matched speed the gap is 1 to 2 points, but the shield family has a gap between 19.7 and 11.8 m/s, so this is indicative only.
* A shield-only variant of the same code reproduces the plain shield exactly (sanity check).

## Honest limitations

* Traffic is highway-env's IDM/MOBIL model: conclusions concern decision-making under uncertainty in simulation, not real-world AV safety.
* Occlusion is modelled as dropout/line-of-sight on a kinematic observation vector, not as rendered sensor data.
* Ensembles of independent PPO seeds disagree for optimisation reasons too; RQ1/RQ2 exist precisely to test whether the disagreement means anything.
* Runs from the `quick` config are pipeline checks. Report only `default`-scale results, with several independent ensembles.

## Author and license

Copyright (c) 2026 Maliha Tabassum. Released under the MIT License (see `LICENSE`); the copyright notice must be kept in copies and substantial portions of the code. If you use this work, please cite it using `CITATION.cff`.
