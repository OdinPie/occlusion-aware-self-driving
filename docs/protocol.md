# Protocol (fixed before running experiments)

## 1. Environment
`DenseMergeEnv` (highway-env `merge` geometry). Policy step = 1 s, simulation at 5 Hz, episode ends on collision, at x > 370 m, or after 30 s.
Actions: lane left, idle, lane right, faster, slower over target speeds {10, 15, 20, 25, 30} m/s.
Reward per step: `clip((v - 10) / 20, 0, 1)`, minus 10 on collision. (highway-env's default reward is positive on every step and therefore rewards driving slowly.)

## 2. Observation model (`UADriveEnv`)
Ego block (x, y, vx, vy) plus the 6 nearest *visible* vehicles (presence, relative x, y, vx, vy), normalised.
Visibility: 150 m range; per-vehicle Markov dropout with stationary hidden-probability `occ_p` (persistence 0.5); optional line-of-sight blocking (1.8 m half-width); Gaussian noise on position (0.5 m, growing with distance) and velocity (0.5 m/s).

## 3. Distributions
| Name | Definition |
|---|---|
| train | `occ_p ~ U(0, 0.6)`, 3-5 main-road + 1-2 ramp vehicles, normal IDM drivers |
| id_pXX | train distribution at fixed `occ_p` in {0, 0.2, 0.4, 0.6} |
| occ_extreme | `occ_p = 0.8` (beyond training range) |
| occ_structured | line-of-sight occlusion (unseen mechanism), `occ_p = 0.2` |
| aggressive | 70% impatient drivers (short headway, marginal-gain lane changes), `occ_p = 0.3` |
| dense | 7-9 main + 3 ramp vehicles, `occ_p = 0.3` |
| fast | surrounding speeds +4 m/s, `occ_p = 0.3` |
| cutin | ramp vehicles spawn near the merge, faster, 60% aggressive, `occ_p = 0.3` |

## 4. Agents
* Ensemble: N PPO members (MLP 64-64), independent seeds, same training distribution; replicated `n_ensembles` times.
* Baselines: single PPO (member 0), PPO trained on full noise-free observations, RecurrentPPO (LSTM 64) on partial observations, always-slow, cruise.
* Rules: pass-through (mean policy); **tiered** (u < tau_mod follow; u < tau_high no acceleration; else brake) on epistemic MI (ensemble) or entropy (single policy); **pessimistic** argmax of `mean p(a) - lambda * std p(a)`; **TTC shield** (constant-velocity TTC computed from *observed* vehicles only) on a single policy, on the ensemble, and combined with tiers.
* Tier thresholds are validation quantiles (held-out seeds, train distribution), never test episodes.

## 5. Signals and labels
Signals per decision: MI, aleatoric, total entropy, action variance, value variance, single-policy entropy.
Labels (simulator ground truth, horizon H = 3 steps): `y_collision` = crash within H; `y_risk` = crash or true constant-velocity TTC < 1.5 s within H.

## 6. Analyses
**RQ1.** AUROC per signal (ID, OOD, all) with episode-clustered bootstrap CIs. *Incremental value*: grouped 5-fold logistic regressions; controls A = {speed, #visible, observed TTC}, B = A + {true occlusion, #hidden}; report the change in AUROC when a signal is added, with clustered bootstrap CI; ECE and reliability; risk-coverage curves.
**RQ2.** Per-scenario signal means with CIs; Spearman correlation with `occ_p` over ID levels plus 0.8; AUROC of "OOD vs ID" for each OOD scenario.
**RQ3.** All variants on identical seeds. Operating points selected on ID return; compared on OOD with paired bootstrap over (ensemble, scenario, seed). Pareto curves (speed vs collision rate); collision difference at matched speed by interpolating the reference family.
**RQ4.** Fork the simulator at high-MI states (above the validation 75th percentile); compare `wait` (brake 2 steps) with `proceed` on change in MI, whether the hidden critical vehicle is revealed, and collisions; AUROC of current signals for predicting "MI falls by at least 30% after waiting".

## 7. Hypotheses
* H1: MI adds a modest AUROC gain over A (and possibly over B).
* H2: MI responds more to distribution shift than to occlusion level.
* H3: tiered braking beats the TTC shield on OOD scenarios, not necessarily in-distribution.
* The null (MI adds nothing beyond TTC and occlusion) is an acceptable, reportable outcome.

## 8. Reporting rules
At least 3 independently trained ensembles; at least 200 episodes per condition; CIs everywhere; state the failure-label definition and both thresholds; never tune on test episodes.
