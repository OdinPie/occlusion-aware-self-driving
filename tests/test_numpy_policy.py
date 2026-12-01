import numpy as np
import pytest

th = pytest.importorskip("torch")
sb3 = pytest.importorskip("stable_baselines3")


def test_numpy_forward_matches_sb3(tmp_path):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    from uadrive.agents.ensemble import NumpyActorCritic, export_numpy
    from uadrive.envs import UADriveEnv

    env = DummyVecEnv([lambda: UADriveEnv()])
    m = PPO("MlpPolicy", env, n_steps=64, batch_size=32, policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])), device="cpu", seed=0)
    export_numpy(m, tmp_path / "m.npz")
    net = NumpyActorCritic.load(tmp_path / "m.npz")
    x = np.random.default_rng(0).normal(size=(4, 35)).astype(np.float32)
    with th.no_grad():
        t = th.as_tensor(x)
        p = m.policy.get_distribution(t).distribution.probs.numpy()
        v = m.policy.predict_values(t).numpy()[:, 0]
    pn, vn = net.forward(x)
    assert np.allclose(p, pn, atol=1e-5) and np.allclose(v, vn, atol=1e-4)
