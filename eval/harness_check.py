"""Checks of the evaluation harness on the real environment (not part of the results).

    python -m eval.harness_check --out runs/_scratch/<name>/harness_check.json
                                 [--n_seeds 4] [--policy_runs RUN_DIR:OBS ...]

1. **Order independence.** An episode's record must depend only on
   (policy, sigma, eval seed). The same seeds are rolled out in a fresh
   environment and in a reused one (after other episodes, in a different
   order) and the records must be identical. This is what makes it valid to
   reuse one environment per worker and to split a file into chunks.
2. **Timing.** Seconds per environment step and per episode for the stand-in
   policy and, for any trained run given with ``--policy_runs``, milliseconds
   per ``PolicyRunner.act`` call. Single process; the thread count and the
   machine load are recorded with the numbers.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from eval.dummy_policy import DummyPolicy
from eval.protocol import EVAL_SEED_BASE
from eval.rollout import make_env, run_episode


def order_independence(n_seeds: int, sigma_mm: float) -> dict[str, Any]:
    seeds = [EVAL_SEED_BASE + i for i in range(n_seeds)]
    policy = DummyPolicy("touch", 0)
    fresh = {s: run_episode(policy, s, sigma_mm) for s in seeds}
    env = make_env(seeds[0], sigma_mm)
    reused = {s: run_episode(policy, s, sigma_mm, env=env) for s in reversed(seeds)}
    again = {s: run_episode(policy, s, sigma_mm, env=env) for s in seeds}
    mismatches = [s for s in seeds if not (fresh[s] == reused[s] == again[s])]
    return {"seeds": seeds, "sigma_mm": sigma_mm, "identical": not mismatches, "mismatched_seeds": mismatches,
            "records_fresh": [fresh[s] for s in seeds]}


def time_env(n_seeds: int, sigma_mm: float) -> dict[str, Any]:
    t0 = time.perf_counter()
    env = make_env(EVAL_SEED_BASE, sigma_mm)
    build_s = time.perf_counter() - t0
    policy = DummyPolicy("touch", 0)
    steps, t_reset, t_total = 0, 0.0, 0.0
    for i in range(n_seeds):
        t1 = time.perf_counter()
        env.reset(seed=EVAL_SEED_BASE + i)
        t_reset += time.perf_counter() - t1
        t1 = time.perf_counter()
        rec = run_episode(policy, EVAL_SEED_BASE + i, sigma_mm, env=env)
        t_total += time.perf_counter() - t1
        steps += rec["steps"]
    reset_s = t_reset / n_seeds
    return {
        "env_build_s": build_s,
        "reset_s": reset_s,
        "episodes": n_seeds,
        "steps": steps,
        "episode_s_mean": t_total / n_seeds,
        "step_ms": 1000.0 * (t_total - n_seeds * reset_s) / max(steps, 1),
        "full_300_step_episode_s": reset_s + 300 * (t_total - n_seeds * reset_s) / max(steps, 1),
    }


def time_episodes(policy_factory: Any, n_seeds: int, sigma_mm: float) -> dict[str, Any]:
    """Wall time of whole episodes (reset + rollout), one process, reused environment."""
    env = make_env(EVAL_SEED_BASE, sigma_mm)
    walls, steps, successes = [], [], 0
    for i in range(n_seeds):
        seed = EVAL_SEED_BASE + i
        policy = policy_factory(seed)
        t0 = time.perf_counter()
        rec = run_episode(policy, seed, sigma_mm, env=env)
        walls.append(time.perf_counter() - t0)
        steps.append(rec["steps"])
        successes += int(rec["success"])
    return {"episodes": n_seeds, "sigma_mm": sigma_mm, "successes": successes, "steps": steps,
            "episode_wall_s": walls, "episode_wall_s_mean": sum(walls) / n_seeds,
            "wall_ms_per_step": 1000.0 * sum(walls) / max(sum(steps), 1)}


def time_expert(n_seeds: int, sigma_mm: float) -> dict[str, Any]:
    from expert.scripted import ScriptedInsertionExpert

    return time_episodes(lambda seed: ScriptedInsertionExpert(seed), n_seeds, sigma_mm)


def time_policy(run_dir: str, obs_mode: str, sigma_mm: float, n_steps: int = 120,
                diffusion_inference_steps: int | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    from policies.infer import PolicyRunner

    runner = PolicyRunner(run_dir, obs_mode)
    load_s = time.perf_counter() - t0
    if diffusion_inference_steps is not None and hasattr(runner.policy, "diffusion"):
        # timing only: lets an older checkpoint be timed at the step count of docs/PROTOCOL.md §10.12
        runner.policy.diffusion.num_inference_steps = int(diffusion_inference_steps)
    env = make_env(EVAL_SEED_BASE, sigma_mm)
    obs = env.reset(seed=EVAL_SEED_BASE)
    runner.reset()
    t_act = 0.0
    for _ in range(n_steps):
        t1 = time.perf_counter()
        action = runner.act(obs)
        t_act += time.perf_counter() - t1
        obs, _r, terminated, truncated, _info = env.step(action)
        if terminated or truncated:
            obs = env.reset(seed=EVAL_SEED_BASE)
            runner.reset()
    inference_steps = getattr(getattr(runner.policy, "diffusion", None), "num_inference_steps", None)
    return {"run_dir": run_dir, "obs": obs_mode, "policy_type": getattr(runner, "policy_type", None),
            "num_inference_steps": None if inference_steps is None else int(inference_steps),
            "import_and_load_s": load_s, "act_ms_mean": 1000.0 * t_act / n_steps,
            "act_s_per_300_step_episode": 300 * t_act / n_steps,
            "whole_episodes": time_episodes(lambda seed: runner, 2, sigma_mm)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--n_seeds", type=int, default=4)
    p.add_argument("--sigma_mm", type=float, default=2.0)
    p.add_argument("--policy_runs", type=str, nargs="*", default=[], help="RUN_DIR:OBS pairs to time")
    p.add_argument("--skip_expert", action="store_true", help="do not time the scripted expert")
    p.add_argument("--diffusion_inference_steps", type=int, default=None,
                   help="timing only: override the DDIM step count of a diffusion checkpoint")
    args = p.parse_args(argv)
    out: dict[str, Any] = {
        "note": "single process; harness check with a stand-in policy, not an evaluation result",
        "cpu_count": os.cpu_count(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "loadavg_start": list(os.getloadavg()),
    }
    out["order_independence"] = order_independence(args.n_seeds, args.sigma_mm)
    out["env_timing"] = time_env(args.n_seeds, args.sigma_mm)
    out["policy_timing"] = []
    if not args.skip_expert:
        out["expert_timing"] = [time_expert(args.n_seeds, s) for s in (2.0, 4.0)]
    for item in args.policy_runs:
        run_dir, obs_mode = item.rsplit(":", 1)
        out["policy_timing"].append(time_policy(run_dir, obs_mode, args.sigma_mm,
                                                diffusion_inference_steps=args.diffusion_inference_steps))
    out["loadavg_end"] = list(os.getloadavg())
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    brief = {k: v for k, v in out.items() if k != "order_independence"}
    brief["order_independent"] = out["order_independence"]["identical"]
    print(json.dumps(brief, indent=2))
    return 0 if out["order_independence"]["identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
