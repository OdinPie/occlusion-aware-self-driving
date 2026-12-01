"""Merge scenario with controllable density, driver behaviour and speeds.

Layout (unchanged from highway-env ``merge-v0``): the ego drives on the right
lane of a two-lane highway while vehicles join from an access ramp.  The ego is
rewarded for speed and for not colliding, and is penalised for forcing merging
vehicles to slow down.  Everything else (traffic count, behaviour mix, speed
offsets, cut-ins) is controlled through the config so that train / OOD splits
can be defined explicitly in ``scenarios.py``.
"""
from __future__ import annotations

import numpy as np
from highway_env import utils
from highway_env.envs.merge_env import MergeEnv
from highway_env.vehicle.behavior import IDMVehicle


class CutInVehicle(IDMVehicle):
    """Impatient driver: short headway, lane changes on marginal gain."""

    TIME_WANTED = 0.9
    DISTANCE_WANTED = 2.0 + IDMVehicle.LENGTH
    POLITENESS = 0.0
    LANE_CHANGE_MIN_ACC_GAIN = 0.05
    LANE_CHANGE_MAX_BRAKING_IMPOSED = 4.0
    LANE_CHANGE_DELAY = 0.5
    COMFORT_ACC_MAX = 4.0


class _NullObservation:
    """The wrapper builds its own observation; skip highway-env's (35% of runtime)."""

    def __init__(self, env):
        self.env = env

    def space(self):
        from gymnasium import spaces

        return spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)

    def observe(self):
        return np.zeros(1, dtype=np.float32)


class DenseMergeEnv(MergeEnv):
    @classmethod
    def default_config(cls) -> dict:
        cfg = super().default_config()
        utils.update_config(
            cfg,
            {
                # the ego must be able to brake well below the traffic speed,
                # otherwise slow leaders make some crashes unavoidable
                "action": {"type": "DiscreteMetaAction", "target_speeds": [10, 15, 20, 25, 30]},
                "policy_frequency": 1,
                "simulation_frequency": 5,  # as in highway-fast-v0
                "duration": 30,  # steps (= seconds)
                "collision_penalty": 10.0,
                "n_highway": 4,
                "n_ramp": 2,
                "aggressive_prob": 0.0,
                "speed_offset": 0.0,
                "cutin": False,
                "screen_width": 900,
                "screen_height": 180,
                "scaling": 5.0,
                "centering_position": [0.3, 0.5],
            },
        )
        return cfg

    def _reward(self, action: int) -> float:
        """Progress-oriented reward.

        highway-env's default merge reward is positive on every step, which
        rewards *slow* driving (more steps before the episode ends at x > 370).
        Here the per-step reward is the normalised speed above 10 m/s and a
        collision costs ``collision_penalty``, so that speed and safety
        genuinely trade off.
        """
        speed = float(np.clip((self.vehicle.speed - 10.0) / 20.0, 0.0, 1.0))
        return speed - self.config["collision_penalty"] * float(self.vehicle.crashed)

    def define_spaces(self) -> None:
        super().define_spaces()
        self.observation_type = _NullObservation(self)
        self.observation_space = self.observation_type.space()

    def _is_truncated(self) -> bool:
        return bool(self.time >= self.config["duration"])

    # ------------------------------------------------------------------ vehicles
    @staticmethod
    def _free(lane_key, s, taken, gap):
        return all(not (k == lane_key and abs(s - s2) < gap) for k, s2 in taken)

    def _driver_class(self):
        if self.np_random.random() < self.config["aggressive_prob"]:
            return CutInVehicle, 3.0
        return IDMVehicle, 0.0

    def _make_vehicles(self) -> None:
        road, rng, cfg = self.road, self.np_random, self.config
        ego = self.action_type.vehicle_class(
            road, road.network.get_lane(("a", "b", 1)).position(30.0, 0.0), speed=30.0
        )
        road.vehicles.append(ego)
        self.vehicle = ego
        taken = [(("a", "b", 1), 30.0)]
        off = float(cfg["speed_offset"])

        for _ in range(int(cfg["n_highway"])):
            for _try in range(50):
                li = int(rng.integers(2))
                s = float(rng.uniform(0.0, 210.0))
                if self._free(("a", "b", li), s, taken, 18.0):
                    break
            else:
                continue
            taken.append((("a", "b", li), s))
            cls, bump = self._driver_class()
            speed = 30.0 + off + float(rng.uniform(-2.0, 2.0))
            v = cls(road, road.network.get_lane(("a", "b", li)).position(s, 0.0), speed=speed)
            v.target_speed = speed + bump
            road.vehicles.append(v)

        lo, hi = (95.0, 145.0) if cfg["cutin"] else (20.0, 140.0)
        for _ in range(int(cfg["n_ramp"])):
            for _try in range(50):
                s = float(rng.uniform(lo, hi))
                if self._free(("j", "k", 0), s, taken, 22.0):
                    break
            else:
                continue
            taken.append((("j", "k", 0), s))
            cls, bump = self._driver_class()
            speed = (float(rng.uniform(24, 28)) if cfg["cutin"] else float(rng.uniform(18, 24))) + off
            v = cls(road, road.network.get_lane(("j", "k", 0)).position(s, 0.0), speed=speed)
            v.target_speed = 30.0 + off + bump
            road.vehicles.append(v)
