import numpy as np

from uadrive.agents.rules import Agent, Shield, Tiered
from uadrive.envs.uadrive_env import FASTER, IDLE, N_FEAT, N_SLOTS, SLOWER, EGO_SCALE, SCALE


class Stub(Agent):
    name = "stub"

    def __init__(self, action, u):
        self.action, self.u = action, u

    def act(self, obs):
        return self.action, dict(mi=self.u, intervened=0)


def test_tiers():
    obs = np.zeros(35)
    assert Tiered(Stub(FASTER, 0.1), "mi", 0.2, 0.5).act(obs)[0] == FASTER
    assert Tiered(Stub(FASTER, 0.3), "mi", 0.2, 0.5).act(obs)[0] == IDLE
    assert Tiered(Stub(IDLE, 0.3), "mi", 0.2, 0.5).act(obs)[0] == IDLE  # moderate tier only blocks acceleration
    assert Tiered(Stub(FASTER, 0.9), "mi", 0.2, 0.5).act(obs)[0] == SLOWER


def _obs_with_vehicle(dx, dvx):
    o = np.zeros((N_SLOTS + 1, N_FEAT))
    o[0] = [1, 0.2, 0.3, 1.0, 0]
    o[1] = [1, dx / SCALE[1], 0, dvx / SCALE[3], 0]
    return o.reshape(-1)


def test_shield_uses_only_observed_vehicles():
    # visible closing vehicle: 20 m ahead at -10 m/s relative -> TTC 1.5 s
    a, aux = Shield(Stub(FASTER, 0.0), 3.0).act(_obs_with_vehicle(20, -10))
    assert a == SLOWER and aux["intervened"] == 1
    # nothing visible -> the shield cannot know, base action passes through
    a, _ = Shield(Stub(FASTER, 0.0), 3.0).act(np.zeros(35))
    assert a == FASTER
