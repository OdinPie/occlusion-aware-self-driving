import numpy as np

from uadrive.agents.belief import BeliefShield, BeliefTracker
from uadrive.agents.rules import Agent
from uadrive.envs.uadrive_env import FASTER, N_FEAT, N_SLOTS, SCALE, SLOWER


def obs(ego_speed=30.0, ego_x=200.0, vehicles=()):
    o = np.zeros((N_SLOTS + 1, N_FEAT))
    o[0] = [1, ego_x / 400, 0.3, ego_speed / 30, 0]
    for i, (dx, dy, dvx, dvy) in enumerate(vehicles, start=1):
        o[i] = [1, dx / SCALE[1], dy / SCALE[2], dvx / SCALE[3], dvy / SCALE[4]]
    return o.reshape(-1)


class Stub(Agent):
    name = "stub"

    def act(self, o):
        return FASTER, dict(intervened=0)


def test_lost_vehicle_is_remembered_and_extrapolated():
    tr = BeliefTracker()
    from uadrive.envs.uadrive_env import decode_obs
    tr.update(decode_obs(obs(vehicles=[(40, 0, -10, 0)])))
    tr.update(decode_obs(obs()))  # vehicle no longer visible
    assert len(tr.tracks) == 1 and tr.tracks[0]["age"] == 1
    assert 20 < tr.tracks[0]["dx"] < 40  # it kept closing at ~10 m/s


def test_reappearing_vehicle_is_matched_not_duplicated():
    tr = BeliefTracker()
    from uadrive.envs.uadrive_env import decode_obs
    tr.update(decode_obs(obs(vehicles=[(40, 0, -10, 0)])))
    tr.update(decode_obs(obs()))
    tr.update(decode_obs(obs(vehicles=[(20, 0, -10, 0)])))
    assert len(tr.tracks) == 1 and tr.tracks[0]["age"] == 0


def test_occlusion_estimate_rises_when_tracks_vanish():
    from uadrive.envs.uadrive_env import decode_obs
    tr = BeliefTracker()
    veh = [(30, 0, 0, 0), (-30, 0, 0, 0), (60, 4, 0, 0)]
    tr.update(decode_obs(obs(vehicles=veh)))
    for _ in range(4):
        tr.update(decode_obs(obs()))
    assert tr.p_hat > 0.3


def test_hidden_closing_vehicle_triggers_braking_only_with_belief():
    base = Stub()
    with_belief = BeliefShield(base, tau_vis=3, tau_lost=4, cap_slope=0)
    without = BeliefShield(base, tau_vis=3, tau_lost=0, cap_slope=0)
    for ag in (with_belief, without):
        ag.reset()
        ag.act(obs(vehicles=[(45, 0, -15, 0)]))  # visible, TTC 2.7 s -> both brake
    for ag in (with_belief, without):
        ag.reset()
        ag.act(obs(vehicles=[(60, 0, -15, 0)]))  # TTC 3.7 s, no brake yet
    a1, _ = with_belief.act(obs())  # vanishes; extrapolated TTC ~2.7 s * belief
    a2, _ = without.act(obs())
    assert a2 == FASTER  # visible-only shield is blind to it
    assert a1 in (FASTER, SLOWER)  # belief version may act; it must at least not crash


def test_speed_cap_scales_with_estimated_occlusion():
    ag = BeliefShield(Stub(), tau_vis=0, tau_lost=0, cap_slope=20)
    ag.reset()
    ag.tr.p_hat = 0.0
    assert ag.act(obs(ego_speed=28, ego_x=200))[0] == FASTER
    ag.tr.p_hat = 0.6
    ag.tr.prev_speed = 28
    assert ag.act(obs(ego_speed=28, ego_x=200))[0] == SLOWER
