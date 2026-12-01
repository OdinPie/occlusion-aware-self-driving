import numpy as np

from uadrive.agents.uncertainty import decompose, signals
from uadrive.envs.geometry import HORIZON, ttc_cv


def test_ttc_closing_vehicle():
    # 20 m ahead, closing at 10 m/s, same lane: contact when the gap shrinks to 5 m -> t = 1.5 s
    assert np.isclose(ttc_cv(20, 0, -10, 0)[0], 1.5)


def test_ttc_no_conflict():
    assert ttc_cv(50, 0, 5, 0)[0] == HORIZON  # pulling away
    assert ttc_cv(20, 8, -10, 0)[0] == HORIZON  # different lane, no lateral convergence
    assert ttc_cv(2, 0, 0, 0)[0] == 0.0  # already overlapping


def test_ttc_merging_vehicle():
    # merging from 4 m laterally at 2 m/s, alongside: enters the lane box after (4-2)/2 = 1 s
    assert np.isclose(ttc_cv(0, 4, 0, -2)[0], 1.0)


def test_identical_members_have_zero_epistemic():
    P = np.tile([0.7, 0.2, 0.1], (5, 1))
    d = decompose(P)
    assert d["mi"] < 1e-9 and d["action_var"] < 1e-12


def test_disagreeing_members_are_epistemic_not_aleatoric():
    P = np.array([[1.0, 0.0], [0.0, 1.0]])  # each member is certain, they disagree
    d = decompose(P)
    assert np.isclose(d["mi"], np.log(2), atol=1e-6)
    assert d["aleatoric"] < 1e-6


def test_uniform_agreeing_members_are_aleatoric():
    P = np.full((4, 2), 0.5)
    d = decompose(P)
    assert d["mi"] < 1e-9 and np.isclose(d["aleatoric"], np.log(2))


def test_decomposition_identity():
    rng = np.random.default_rng(0)
    P = rng.dirichlet(np.ones(5), size=6)
    d = decompose(P)
    assert np.isclose(d["total_entropy"], d["aleatoric"] + d["mi"])
    assert "value_var" in signals(P, np.arange(6.0))
