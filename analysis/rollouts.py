"""Re-run single evaluation episodes to record end-effector traces and video frames.

The per-episode evaluation records (docs/PROTOCOL.md §8) hold outcomes, not trajectories, so the
path figure and the demo video replay chosen episodes with the same eval seed and noise level.
Each replay is compared with its evaluation record (success and step count); a mismatch is
stored in the trace and shown in the figure, never hidden.

`true_hole_xy` is read from `info` for plotting only. It is never passed to a policy.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from analysis.load import REPO_ROOT, Inputs, fmt_sigma, same_sigma


def make_actor(policy: str, obs: str, seed: int, eval_seed: int, runs_dir: Path):
    if policy == "expert":
        from expert.scripted import ScriptedInsertionExpert
        return ScriptedInsertionExpert(seed=eval_seed)
    from policies.infer import PolicyRunner
    return PolicyRunner(str(runs_dir / f"{policy}_{obs}_s{seed}"), obs_mode=obs, device="cpu")


def rollout(actor, eval_seed: int, sigma_mm: float, render: bool = False,
            on_frame: Callable[[np.ndarray, int, dict], None] | None = None, render_every: int = 2) -> dict:
    """One episode with the same seeding as eval/rollout.py `run_episode`: the environment is built
    and reset with the eval seed, torch is seeded with it, then the policy is reset."""
    import sys

    from sim.env import TactileInsertionEnv
    env = TactileInsertionEnv(seed=int(eval_seed), noise_sigma_mm=float(sigma_mm), render=render)
    obs = env.reset(seed=int(eval_seed))
    if "torch" in sys.modules:
        sys.modules["torch"].manual_seed(int(eval_seed))
    actor.reset()
    ee = [np.asarray(obs["state"][:3], dtype=np.float32)]
    est = np.asarray(obs["hole_estimate"], dtype=np.float32).copy()
    force, depth = [], [0.0]
    info: dict = {}
    steps = 0
    rendered = 0
    while True:
        action = np.asarray(actor.act(obs), dtype=np.float32).reshape(-1)
        if not np.all(np.isfinite(action)):   # the evaluation ends such an episode as "diverged"
            break
        obs, _, terminated, truncated, info = env.step(action)
        steps += 1
        ee.append(np.asarray(obs["state"][:3], dtype=np.float32))
        force.append(float(np.linalg.norm(obs["wrist_ft"][:3])))
        depth.append(float(info.get("insertion_depth_m", 0.0)))
        if render and on_frame is not None and (steps % render_every == 0 or terminated or truncated):
            frame = env.render_frame()
            if frame is not None:
                rendered += 1
                on_frame(np.asarray(frame), steps, info)
        if terminated or truncated:
            break
    return {"ee_xyz": np.stack(ee), "depth_m": np.asarray(depth, dtype=np.float32),
            "wrist_force_n": np.asarray(force, dtype=np.float32), "hole_estimate": est,
            "true_hole_xy": np.asarray(info.get("true_hole_xy", est), dtype=np.float32),
            "eval_seed": int(eval_seed), "sigma_mm": float(sigma_mm), "success": bool(info.get("success", False)),
            "steps": int(steps), "rendered_frames": int(rendered), "synthetic": False}


def eval_record(inp: Inputs, policy: str, obs: str, seed: int, sigma_mm: float, eval_seed: int) -> dict | None:
    src = inp.expert_episodes if policy == "expert" else inp.episodes
    for e in src:
        if e["eval_seed"] == eval_seed and same_sigma(e["sigma_mm"], sigma_mm) and (
                policy == "expert" or (e["policy"] == policy and e["obs"] == obs and e["seed"] == seed)):
            return e
    return None


def record_trace(inp: Inputs, policy: str, obs: str, seed: int, sigma_mm: float, eval_seed: int,
                 out_dir: Path, runs_dir: Path | None = None, render: bool = False, on_frame=None) -> dict:
    runs_dir = runs_dir or REPO_ROOT / "runs"
    actor = make_actor(policy, obs, seed, eval_seed, runs_dir)
    tr = rollout(actor, eval_seed, sigma_mm, render=render, on_frame=on_frame)
    rec = eval_record(inp, policy, obs, seed, sigma_mm, eval_seed)
    tr["matches_eval_record"] = bool(rec is not None and bool(rec["success"]) == tr["success"] and int(rec["steps"]) == tr["steps"])
    run = "expert" if policy == "expert" else f"{policy}_{obs}_s{seed}"
    tr.update(policy=policy, obs=obs, run=run, seed=int(seed), kind="expert" if policy == "expert" else "policy")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{run}_sigma{fmt_sigma(sigma_mm)}_e{eval_seed}.npz", **tr)
    return tr


def record_search_path_traces(inp: Inputs, out_dir: Path, n_seeds: int = 6, train_seed: int = 0) -> list[dict]:
    """Fixed rule: lowest sigma, training seed 0, the first `n_seeds` eval seeds in the records."""
    sigma = min(inp.sigmas)
    eval_seeds = sorted({e["eval_seed"] for e in inp.episodes})[:n_seeds]
    out = []
    for policy in sorted({e["policy"] for e in inp.episodes}):
        for obs in ("touch", "notouch"):
            for es in eval_seeds:
                out.append(record_trace(inp, policy, obs, train_seed, sigma, es, out_dir))
    return out
