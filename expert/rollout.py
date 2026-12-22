"""Roll the scripted expert out in the environment and record what a policy would see.

Only observations and the expert's own actions are recorded. The single value
read from the environment's ``info`` dict is the ``success`` flag.

Two actions are recorded per step (docs/PROTOCOL.md §10.25, DART-style labels):

* ``action_executed``: what was sent to ``env.step`` (the clean action plus the
  data-collection noise, clipped to the per-step limit, cast to float32). Replaying
  it in the simulator reproduces the episode.
* ``action_clean``: the expert's intended action at the same step
  (``ScriptedInsertionExpert.last_clean_action``, clipped to the per-step limit by the
  expert, cast to float32). It is the training label. It is never sent to the
  environment, so recording it does not change execution.

With ``action_noise_mm == 0`` the two are identical.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from expert.scripted import OBS_KEYS, ExpertParams, Phase, ScriptedInsertionExpert
from sim.constants import ACTION_LIMIT_M, MAX_STEPS

# Evaluation scenes use seeds EVAL_SEED_BASE + i (docs/PROTOCOL.md §8). Demonstrations and
# expert tuning must never use them.
EVAL_SEED_BASE = 10_000
EVAL_SEED_COUNT = 50
# Seeds used to tune and check the expert; disjoint from demonstrations (0..) and evaluation.
TUNING_SEED_BASE = 20_000


def overlaps_eval_seeds(seed_base: int, n: int) -> bool:
    return seed_base < EVAL_SEED_BASE + EVAL_SEED_COUNT and seed_base + n > EVAL_SEED_BASE


def run_episode(env: Any, expert: ScriptedInsertionExpert, seed: int,
                max_steps: int = MAX_STEPS) -> dict:
    """One episode. Returns the docs/PROTOCOL.md §4 arrays and scalars plus a ``diag`` dict
    (phase bookkeeping and force statistics computed from observations)."""
    obs = env.reset(seed=seed)
    expert.reset()
    rec: dict[str, list] = {k: [] for k in OBS_KEYS}
    actions: list[np.ndarray] = []
    clean_actions: list[np.ndarray] = []
    phases: list[int] = []
    success = False
    for _ in range(max_steps):
        action = expert.act(obs)
        for k in OBS_KEYS:
            rec[k].append(np.asarray(obs[k], dtype=np.float32).copy())
        actions.append(np.asarray(action, dtype=np.float32).copy())
        # Read after act() and before step(): the clean action of this very step.
        clean_actions.append(np.clip(np.asarray(expert.last_clean_action, dtype=np.float64),
                                     -ACTION_LIMIT_M, ACTION_LIMIT_M).astype(np.float32))
        phases.append(int(expert.phase))
        obs, _reward, terminated, truncated, info = env.step(action)
        success = bool(info["success"])
        if terminated or truncated:
            break
    steps = len(actions)
    wrist = np.stack(rec["wrist_ft"])
    force_mag = np.linalg.norm(wrist[:, :3], axis=1)
    phase_arr = np.asarray(phases)
    episode = {k: np.stack(v).astype(np.float32) for k, v in rec.items()}
    episode["action_executed"] = np.stack(actions).astype(np.float32)
    episode["action_clean"] = np.stack(clean_actions).astype(np.float32)
    episode["phase"] = phase_arr.astype(np.int8)   # analysis only; not written to the raw file
    episode["success"] = success
    episode["steps"] = steps
    episode["diag"] = {
        "final_phase": Phase(int(phase_arr[-1])).name,
        "phase_steps": {ph.name: int(np.sum(phase_arr == int(ph))) for ph in Phase},
        "peak_obs_force_n": float(force_mag.max()),
        "mean_search_force_n": float(force_mag[phase_arr == int(Phase.SEARCH)].mean())
        if np.any(phase_arr == int(Phase.SEARCH)) else 0.0,
        "bias_steps": int(expert.bias_steps),
        "probe_steps": int(expert.probe_steps),
        "final_ee_z_m": float(np.asarray(obs["state"])[2]),
    }
    return episode


# ----------------------------------------------------------------- workers
_WORKER: dict[str, Any] = {}


def _init_worker(sigma_mm: float, action_noise_mm: float, params: ExpertParams,
                 out_dir: str | None) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from sim.env import TactileInsertionEnv   # imported here so each process builds its own model
    _WORKER["sim"] = TactileInsertionEnv(seed=0, noise_sigma_mm=sigma_mm)
    _WORKER["sigma_mm"] = float(sigma_mm)
    _WORKER["action_noise_mm"] = float(action_noise_mm)
    _WORKER["params"] = params
    _WORKER["out_dir"] = out_dir


def _run_one(job: tuple[int, int]) -> dict:
    index, seed = job
    t0 = time.time()
    expert = ScriptedInsertionExpert(seed=seed, action_noise_mm=_WORKER["action_noise_mm"],
                                     params=_WORKER["params"])
    ep = run_episode(_WORKER["sim"], expert, seed)
    out_dir = _WORKER["out_dir"]
    if out_dir is not None:
        np.savez_compressed(
            Path(out_dir) / f"ep_{index:05d}.npz",
            state=ep["state"], hole_estimate=ep["hole_estimate"],
            touch_taxels=ep["touch_taxels"], wrist_ft=ep["wrist_ft"],
            action_clean=ep["action_clean"], action_executed=ep["action_executed"],
            success=np.bool_(ep["success"]), seed=np.int64(seed),
            sigma_mm=np.float32(_WORKER["sigma_mm"]), steps=np.int64(ep["steps"]),
        )
    est_offset = ep["hole_estimate"][0] - ep["state"][0, :2]
    return {"index": index, "seed": seed, "success": bool(ep["success"]), "steps": int(ep["steps"]),
            "wall_s": round(time.time() - t0, 3),
            "start_to_estimate_mm": float(np.linalg.norm(est_offset) * 1e3), **ep["diag"]}


def run_many(seeds: list[int], sigma_mm: float, action_noise_mm: float, params: ExpertParams,
             workers: int, out_dir: str | None) -> list[dict]:
    """Run one episode per seed, in ``workers`` processes. Results are ordered by index."""
    jobs = list(enumerate(seeds))
    init_args = (sigma_mm, action_noise_mm, params, out_dir)
    if workers <= 1:
        _init_worker(*init_args)
        rows = [_run_one(j) for j in jobs]
    else:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=init_args) as pool:
            rows = list(pool.imap_unordered(_run_one, jobs, chunksize=1))
    return sorted(rows, key=lambda r: r["index"])


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    ok = [r for r in rows if r["success"]]
    failed = [r for r in rows if not r["success"]]
    breakdown: dict[str, int] = {}
    for r in failed:
        key = f"ended_in_{r['final_phase']}"
        breakdown[key] = breakdown.get(key, 0) + 1
    return {
        "n": n,
        "successes": len(ok),
        "success_rate": (len(ok) / n) if n else 0.0,
        "mean_steps": float(np.mean([r["steps"] for r in rows])) if n else 0.0,
        "mean_steps_success": float(np.mean([r["steps"] for r in ok])) if ok else None,
        "median_steps_success": float(np.median([r["steps"] for r in ok])) if ok else None,
        "mean_peak_obs_force_n": float(np.mean([r["peak_obs_force_n"] for r in rows])) if n else 0.0,
        "max_peak_obs_force_n": float(np.max([r["peak_obs_force_n"] for r in rows])) if n else 0.0,
        "failure_breakdown": breakdown,
        "failed_seeds": [r["seed"] for r in failed],
    }


def physical_cores() -> int:
    """Physical core count (falls back to half the logical count)."""
    try:
        pairs = set()
        phys = core = None
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("physical id"):
                    phys = line.split(":")[1].strip()
                elif line.startswith("core id"):
                    core = line.split(":")[1].strip()
                elif not line.strip():
                    if phys is not None and core is not None:
                        pairs.add((phys, core))
                    phys = core = None
        if pairs:
            return len(pairs)
    except OSError:
        pass
    return max(1, (os.cpu_count() or 2) // 2)
