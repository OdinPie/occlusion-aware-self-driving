"""Train the PPO members, the full-observation reference and the LSTM baseline.

Layout written under ``models/<run>/``::

    ens0/m0.zip  m0.npz  m1.zip ...   ensemble members (partial observations)
    full/s0.zip  s0.npz               PPO trained with full, noise-free observations
    lstm/s0.zip                       RecurrentPPO trained with partial observations

``.npz`` holds the actor-critic weights for torch-free inference.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ..config import models_dir


def _train_one(job: dict) -> str:
    import torch as th
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    from ..agents.ensemble import export_numpy
    from ..envs import FULL_OBS_TRAIN, TRAIN, UADriveEnv

    th.set_num_threads(1)
    out = Path(job["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.with_suffix(".zip").exists() and not job.get("force"):
        return f"skip {out}"
    scenario = FULL_OBS_TRAIN if job["kind"] == "full" else TRAIN
    env = DummyVecEnv([lambda: Monitor(UADriveEnv(scenario))])
    kw = dict(seed=job["seed"], device="cpu", verbose=0, **job["ppo"])
    t0 = time.time()
    if job["kind"] == "lstm":
        from sb3_contrib import RecurrentPPO

        model = RecurrentPPO("MlpLstmPolicy", env, policy_kwargs=dict(lstm_hidden_size=64, n_lstm_layers=1, net_arch=dict(pi=[64], vf=[64])), **kw)
    else:
        arch = job["net_arch"]
        model = PPO("MlpPolicy", env, policy_kwargs=dict(net_arch=dict(pi=arch, vf=arch)), **kw)
    model.learn(total_timesteps=job["steps"])
    model.save(out.with_suffix(".zip"))
    if job["kind"] != "lstm":
        export_numpy(model, out.with_suffix(".npz"))
    return f"done {out.relative_to(out.parents[2])} in {time.time() - t0:.0f}s"


def build_jobs(cfg) -> list[dict]:
    t = cfg["training"]
    root = models_dir(cfg)
    common = dict(ppo=t["ppo"], net_arch=t["net_arch"], steps=t["total_timesteps"])
    jobs, seed = [], int(cfg["seed"]) * 10_000
    for e in range(t["n_ensembles"]):
        for m in range(t["members_per_ensemble"]):
            seed += 1
            jobs.append(dict(kind="member", seed=seed, out=str(root / f"ens{e}" / f"m{m}"), **common))
    for s in range(t["n_full_obs"]):
        seed += 1
        jobs.append(dict(kind="full", seed=seed, out=str(root / "full" / f"s{s}"), **common))
    for s in range(t["n_lstm"]):
        seed += 1
        jobs.append(dict(kind="lstm", seed=seed, out=str(root / "lstm" / f"s{s}"), **common))
    return jobs


def train_all(cfg, jobs_parallel: int = 1, force: bool = False) -> None:
    jobs = build_jobs(cfg)
    for j in jobs:
        j["force"] = force
    root = models_dir(cfg)
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(dict(cfg), indent=2))
    print(f"{len(jobs)} training runs, {cfg['training']['total_timesteps']} steps each", flush=True)
    if jobs_parallel > 1:
        with ProcessPoolExecutor(jobs_parallel) as ex:
            for msg in ex.map(_train_one, jobs):
                print(msg, flush=True)
    else:
        for j in jobs:
            try:
                print(_train_one(j), flush=True)
            except Exception as exc:  # keep going; a failed LSTM run should not lose the ensembles
                print(f"FAILED {j['out']}: {exc!r}", flush=True)
