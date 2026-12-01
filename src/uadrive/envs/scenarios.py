"""Scenario presets: the training distribution and every OOD split.

The splits are fixed here, *before* any experiment is run, to avoid post-hoc
choices.  Occlusion probability ``occ_p`` is the per-vehicle probability of a
vehicle being hidden from the agent at any instant.
"""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Scenario:
    name: str
    occ_p: tuple = (0.0, 0.0)  # sampled U(lo, hi) per episode
    n_highway: tuple = (3, 5)  # inclusive integer range
    n_ramp: tuple = (1, 2)
    aggressive_prob: float = 0.0
    speed_offset: float = 0.0
    cutin: bool = False
    geometric: bool = False  # line-of-sight occlusion by other vehicles
    pos_noise: float = 0.5  # metres (grows with distance)
    vel_noise: float = 0.5  # m/s
    persistence: float = 0.5  # temporal persistence of random dropout
    group: str = "id"  # "id" or "ood" (used by the analysis)


TRAIN = Scenario("train", occ_p=(0.0, 0.6))
FULL_OBS_TRAIN = Scenario("train_full", occ_p=(0.0, 0.0), pos_noise=0.0, vel_noise=0.0)

# In-distribution evaluation levels (inside the training range)
ID_LEVELS = (0.0, 0.2, 0.4, 0.6)
# Out-of-distribution evaluation (all evaluated at occ_p = 0.3 unless stated)
OOD = {
    "occ_extreme": Scenario("occ_extreme", occ_p=(0.8, 0.8), group="ood"),
    "occ_structured": Scenario("occ_structured", occ_p=(0.2, 0.2), geometric=True, group="ood"),
    "aggressive": Scenario("aggressive", occ_p=(0.3, 0.3), aggressive_prob=0.7, group="ood"),
    "dense": Scenario("dense", occ_p=(0.3, 0.3), n_highway=(7, 9), n_ramp=(3, 3), group="ood"),
    "fast": Scenario("fast", occ_p=(0.3, 0.3), speed_offset=4.0, group="ood"),
    "cutin": Scenario("cutin", occ_p=(0.3, 0.3), aggressive_prob=0.6, cutin=True, group="ood"),
}


def id_scenario(p: float) -> Scenario:
    return replace(TRAIN, name=f"id_p{int(round(p * 100)):02d}", occ_p=(p, p), group="id")


def all_eval_scenarios(id_levels=ID_LEVELS, ood_names=None):
    out = {s.name: s for s in (id_scenario(p) for p in id_levels)}
    for k, s in OOD.items():
        if ood_names is None or k in ood_names:
            out[k] = s
    return out


def custom(**kw) -> Scenario:
    """Build a scenario for the interactive demo (starts from the train dist.)."""
    return replace(TRAIN, name="custom", group="custom", **kw)
