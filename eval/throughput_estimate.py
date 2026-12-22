"""Extrapolate the wall time of the full evaluation from the harness measurements.

    python -m eval.throughput_estimate --harness runs/_scratch/<name>/harness_check.json
                                       --out runs/_scratch/<name>/throughput_estimate.json
                                       [--workers 11] [--sigma4_seeds 3]

Inputs are the single-process timings written by ``eval.harness_check``
(seconds per environment step, milliseconds per policy call). The estimate is
an upper bound on work: every episode is assumed to run all 300 steps (a
successful episode stops earlier). Parallel speed-up is not measured here, so
the wall time is given for ideal scaling and for an assumed 1.5x slowdown when
all workers share the machine. These are planning numbers, not results.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--harness", type=str, required=True)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--workers", type=int, default=11)
    p.add_argument("--n_episodes", type=int, default=50)
    p.add_argument("--sigma4_seeds", type=int, default=3, help="training seeds evaluated at sigma = 4 mm (3 = full)")
    p.add_argument("--slowdown", type=float, default=1.5)
    args = p.parse_args(argv)

    h = json.loads(Path(args.harness).read_text(encoding="utf-8"))
    env_s = h["env_timing"]["full_300_step_episode_s"]
    act_s = {t["policy_type"]: t["act_s_per_300_step_episode"] for t in h["policy_timing"]}
    load_s = max((t["import_and_load_s"] for t in h["policy_timing"]), default=0.0)
    runs_per_policy = 2 * (3 + args.sigma4_seeds)          # obs modes x (sigma-2 seeds + sigma-4 seeds)
    n_policy = runs_per_policy * args.n_episodes           # episodes per policy type
    n_expert = 2 * args.n_episodes
    expert_timing = h.get("expert_timing") or []
    # the expert's measured mean episode time when available (its episodes end on success), else a full episode
    expert_s = (sum(t["episode_wall_s_mean"] for t in expert_timing) / len(expert_timing)) if expert_timing else env_s
    work = {
        "act": n_policy * (env_s + act_s.get("act", 0.0)),
        "diffusion": n_policy * (env_s + act_s.get("diffusion", 0.0)),
        "expert": n_expert * expert_s,
    }
    total = sum(work.values())
    startup = load_s + h["env_timing"]["env_build_s"]      # per worker, paid once in parallel
    ideal = total / args.workers + startup
    out = {
        "note": "planning estimate from single-process timings; every episode assumed to run 300 steps",
        "source": args.harness,
        "workers": args.workers,
        "episodes": {"act": n_policy, "diffusion": n_policy, "expert": n_expert, "total": 2 * n_policy + n_expert},
        "sigma4_training_seeds": args.sigma4_seeds,
        "per_300_step_episode_s": {"env": env_s, **{f"{k}_inference": v for k, v in act_s.items()}},
        "expert_episode_s_measured_mean": expert_s if expert_timing else None,
        "diffusion_inference_steps": next(
            (t.get("num_inference_steps") for t in h["policy_timing"] if t["policy_type"] == "diffusion"), None),
        "worker_seconds": {**work, "total": total},
        "wall_min_ideal_scaling": ideal / 60.0,
        "assumed_slowdown": args.slowdown,
        "wall_min_with_slowdown": (total * args.slowdown / args.workers + startup) / 60.0,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
