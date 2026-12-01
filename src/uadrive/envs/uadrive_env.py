"""Partially observable wrapper around :class:`DenseMergeEnv`.

The simulator keeps the true state of every vehicle.  The agent only receives a
vector built from what the sensor model lets through:

* sensor range (``SENSOR_RANGE`` m),
* random per-vehicle dropout with probability ``occ_p`` (temporally persistent),
* optional line-of-sight occlusion by other vehicles (``geometric``),
* position / velocity noise on the vehicles that remain visible.

Hidden vehicles are simply *absent* from the observation, so the agent cannot
tell "nobody there" from "somebody hidden".  The ground truth is returned in
``info`` for analysis only.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .dense_merge import DenseMergeEnv
from .geometry import HORIZON, min_ttc, ttc_cv
from .scenarios import TRAIN, Scenario

SENSOR_RANGE = 150.0
N_SLOTS = 6  # visible vehicles encoded in the observation (nearest first)
N_FEAT = 5
OBS_DIM = (N_SLOTS + 1) * N_FEAT
SCALE = np.array([1.0, 100.0, 12.0, 30.0, 6.0])  # presence, dx, dy, dvx, dvy
EGO_SCALE = np.array([400.0, 12.0, 30.0, 6.0])  # x, y, vx, vy
ACTIONS = ["LANE_LEFT", "IDLE", "LANE_RIGHT", "FASTER", "SLOWER"]
SLOWER, IDLE, FASTER = 4, 1, 3


def decode_obs(obs: np.ndarray) -> dict:
    """Invert the normalisation: what the agent can actually see, in SI units."""
    o = np.asarray(obs, dtype=float).reshape(N_SLOTS + 1, N_FEAT)
    ego, oth = o[0], o[1:]
    present = oth[:, 0] > 0.5
    return dict(
        ego_x=ego[1] * EGO_SCALE[0],
        ego_speed=ego[3] * EGO_SCALE[2],
        present=present,
        dx=oth[:, 1] * SCALE[1],
        dy=oth[:, 2] * SCALE[2],
        dvx=oth[:, 3] * SCALE[3],
        dvy=oth[:, 4] * SCALE[4],
    )


def observed_min_ttc(obs: np.ndarray) -> float:
    d = decode_obs(obs)
    return min_ttc(d["dx"], d["dy"], d["dvx"], d["dvy"], d["present"])


class UADriveEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 5}

    def __init__(self, scenario: Scenario = TRAIN, render_mode: str | None = None):
        super().__init__()
        self.scenario = scenario
        self.render_mode = render_mode
        self.env = DenseMergeEnv(render_mode=render_mode)
        self.observation_space = spaces.Box(-3.0, 3.0, (OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(5)
        self._hidden: dict[int, bool] = {}
        self._cur: dict = {}
        self._gt: dict = {}

    # ------------------------------------------------------------------ helpers
    def set_scenario(self, scenario: Scenario) -> None:
        self.scenario = scenario

    def _sample(self) -> dict:
        s, r = self.scenario, self.np_random
        return dict(
            occ_p=float(r.uniform(*s.occ_p)) if s.occ_p[0] < s.occ_p[1] else float(s.occ_p[0]),
            n_highway=int(r.integers(s.n_highway[0], s.n_highway[1] + 1)),
            n_ramp=int(r.integers(s.n_ramp[0], s.n_ramp[1] + 1)),
        )

    def _update_hidden(self, keys, p: float) -> dict[int, bool]:
        """Markov dropout whose stationary hidden-probability equals ``p``.

        Keys are indices into ``road.vehicles`` (stable under deepcopy, which the
        fork experiment relies on).
        """
        rho = self.scenario.persistence
        out = {}
        for k in keys:
            if k not in self._hidden:
                h = self.np_random.random() < p
            elif self._hidden[k]:
                h = self.np_random.random() < rho + (1 - rho) * p
            else:
                h = self.np_random.random() < (1 - rho) * p
            out[k] = bool(h)
        self._hidden = out
        return out

    @staticmethod
    def _blocked(ego_xy, tgt_xy, others_xy, half_width=1.8):
        """True where another vehicle sits on the ego -> target line of sight."""
        seg = tgt_xy - ego_xy
        L2 = float(seg @ seg) + 1e-9
        for o in others_xy:
            t = float((o - ego_xy) @ seg) / L2
            if 0.05 < t < 0.95 and np.linalg.norm(ego_xy + t * seg - o) < half_width:
                return True
        return False

    def _observe(self) -> np.ndarray:
        env = self.env.unwrapped
        ego = env.vehicle
        sc = self.scenario
        ego_xy = np.asarray(ego.position, dtype=float)
        ego_v = np.asarray(ego.velocity, dtype=float)
        others = [(i, v) for i, v in enumerate(env.road.vehicles) if v is not ego]
        others.sort(key=lambda iv: float(np.linalg.norm(iv[1].position - ego.position)))

        rel = np.array([[*(np.asarray(v.position) - ego_xy), *(np.asarray(v.velocity) - ego_v)] for _, v in others]).reshape(-1, 4)
        hidden_rand = self._update_hidden([i for i, _ in others], self._cur["occ_p"])

        visible = []
        for k, (vi, v) in enumerate(others):
            hid = hidden_rand[vi] or abs(rel[k, 0]) > SENSOR_RANGE
            if not hid and sc.geometric:
                closer = [np.asarray(o.position) for j, (_, o) in enumerate(others) if j != k and abs(rel[j, 0]) < abs(rel[k, 0])]
                hid = self._blocked(ego_xy, np.asarray(v.position), closer)
            visible.append(not hid)
        visible = np.array(visible, dtype=bool)

        # ground truth bookkeeping (analysis only)
        ttc_all = ttc_cv(rel[:, 0], rel[:, 1], rel[:, 2], rel[:, 3]) if len(others) else np.array([HORIZON])
        crit = int(np.argmin(ttc_all)) if len(others) else -1
        obs = np.zeros((N_SLOTS + 1, N_FEAT), dtype=np.float32)
        obs[0] = [1.0, ego_xy[0] / EGO_SCALE[0], ego_xy[1] / EGO_SCALE[1], ego_v[0] / EGO_SCALE[2], ego_v[1] / EGO_SCALE[3]]
        vis_idx = np.where(visible)[0][:N_SLOTS]
        for slot, k in enumerate(vis_idx, start=1):
            dx, dy, dvx, dvy = rel[k]
            noise_scale = 1.0 + abs(dx) / 50.0
            dx += self.np_random.normal(0, sc.pos_noise * noise_scale)
            dy += self.np_random.normal(0, 0.3 * sc.pos_noise * noise_scale)
            dvx += self.np_random.normal(0, sc.vel_noise)
            dvy += self.np_random.normal(0, 0.3 * sc.vel_noise)
            obs[slot] = np.clip([1.0, dx / SCALE[1], dy / SCALE[2], dvx / SCALE[3], dvy / SCALE[4]], -3, 3)
        self._gt = dict(
            n_total=len(others),
            n_visible=int(visible.sum()),
            n_hidden=int((~visible).sum()),
            ttc_true=float(ttc_all.min()),
            critical_hidden=bool(len(others) and not visible[crit]),
            crit_vid=int(others[crit][0]) if len(others) else -1,
            visible_vids=[int(others[k][0]) for k in range(len(others)) if visible[k]],
            hidden_vids=[int(others[k][0]) for k in range(len(others)) if not visible[k]],
            ego_speed=float(ego.speed),
            ego_x=float(ego_xy[0]),
            ttc_obs=observed_min_ttc(obs),
            occ_p=self._cur["occ_p"],
            scenario=sc.name,
        )
        return obs.reshape(-1)

    # ---------------------------------------------------------------------- API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._cur = self._sample()
        self._hidden = {}
        self.env.configure(
            dict(
                n_highway=self._cur["n_highway"],
                n_ramp=self._cur["n_ramp"],
                aggressive_prob=self.scenario.aggressive_prob,
                speed_offset=self.scenario.speed_offset,
                cutin=self.scenario.cutin,
            )
        )
        self.env.reset(seed=None if seed is None else int(seed))
        return self._observe(), dict(self._gt)

    def step(self, action):
        _, reward, terminated, truncated, info = self.env.step(int(action))
        obs = self._observe()
        info = dict(info)
        info.update(self._gt)
        info["crashed"] = bool(self.env.unwrapped.vehicle.crashed)
        info["reached_end"] = bool(terminated and not info["crashed"])
        return obs, float(reward), bool(terminated), bool(truncated), info

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()
