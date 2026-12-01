import copy
import dataclasses

import numpy as np

from uadrive.envs import OOD, TRAIN, UADriveEnv, decode_obs
from uadrive.envs.uadrive_env import OBS_DIM


def _env(**kw):
    return UADriveEnv(dataclasses.replace(TRAIN, name="t", **kw))


def test_shapes_and_gt():
    env = _env(occ_p=(0.0, 0.0))
    obs, info = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,) and env.observation_space.contains(obs)
    obs, r, te, tr, info = env.step(1)
    for k in ("crashed", "n_visible", "n_hidden", "ttc_true", "critical_hidden"):
        assert k in info


def test_full_occlusion_hides_everything():
    env = _env(occ_p=(1.0, 1.0))
    obs, info = env.reset(seed=1)
    assert info["n_visible"] == 0 and not decode_obs(obs)["present"].any()


def test_no_occlusion_shows_everything_in_range():
    env = _env(occ_p=(0.0, 0.0), n_highway=(3, 3), n_ramp=(1, 1))
    _, info = env.reset(seed=2)
    assert info["n_hidden"] == 0


def test_seed_reproducible():
    a = _env().reset(seed=5)[0]
    b = _env().reset(seed=5)[0]
    assert np.allclose(a, b)


def test_hidden_fraction_matches_occ_p():
    env = _env(occ_p=(0.5, 0.5))
    hid = tot = 0
    for s in range(30):
        _, info = env.reset(seed=s)
        hid, tot = hid + info["n_hidden"], tot + info["n_total"]
    assert 0.35 < hid / tot < 0.65


def test_fork_is_exact():
    env = UADriveEnv(OOD["aggressive"])
    env.reset(seed=3)
    for _ in range(3):
        env.step(3)
    e2 = copy.deepcopy(env)
    for _ in range(3):
        assert np.allclose(env.step(3)[0], e2.step(3)[0])


def test_cruise_collides_often_and_slow_does_not():
    env = _env(occ_p=(0.0, 0.0))
    def crash_rate(a):
        c = 0
        for s in range(20):
            env.reset(seed=s)
            done = False
            while not done:
                _, _, te, tr, info = env.step(a)
                done = te or tr
            c += info["crashed"]
        return c / 20
    assert crash_rate(4) < crash_rate(3)
