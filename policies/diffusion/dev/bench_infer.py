"""Time one DDIM action-chunk generation on CPU for the project's Diffusion Policy config.

Run from the repo root:
    python policies/diffusion/dev/bench_infer.py [--threads 1] [--reps 100] [--run_dir runs/_scratch/<run>]

Without --run_dir the network has random weights (the cost of a forward pass does not
depend on the weight values) and only the model is timed. With --run_dir the trained
checkpoint is loaded through policies.infer.PolicyRunner and the whole act() path is
timed, including normalisation.

Output: JSON in $SCRATCH_OUT (default runs/_scratch/diffusion_dev). Scratch only, never results/.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

OUT_DIR = Path(os.environ.get("SCRATCH_OUT", "runs/_scratch/diffusion_dev"))
ENV_DIMS = {"touch": 26, "notouch": 2}


def summarise(samples_s: list[float]) -> dict:
    ms = np.asarray(samples_s, dtype=np.float64) * 1e3
    return {
        "n": int(ms.size),
        "median_ms": float(np.median(ms)),
        "mean_ms": float(ms.mean()),
        "p95_ms": float(np.percentile(ms, 95)),
        "max_ms": float(ms.max()),
        "min_ms": float(ms.min()),
    }


def build_policy(env_dim: int):
    import draccus
    import lerobot.policies  # noqa: F401
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

    from policies.diffusion import config as dp

    cfg = draccus.parse(
        config_class=TrainPipelineConfig,
        args=["--dataset.repo_id=local/none", "--policy.device=cpu", "--policy.push_to_hub=false", *dp.policy_cli_args()],
    ).policy
    cfg.input_features = {
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(4,)),
        "observation.environment_state": PolicyFeature(type=FeatureType.ENV, shape=(env_dim,)),
    }
    cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(3,))}
    policy = DiffusionPolicy(cfg)
    policy.eval()
    return policy


def time_model_only(obs_mode: str, reps: int, inference_steps: int) -> dict:
    import torch

    env_dim = ENV_DIMS[obs_mode]
    torch.manual_seed(0)
    policy = build_policy(env_dim)
    policy.diffusion.num_inference_steps = inference_steps
    n_obs = policy.config.n_obs_steps
    batch = {
        "observation.state": torch.rand(1, n_obs, 4) * 2 - 1,
        "observation.environment_state": torch.rand(1, n_obs, env_dim) * 2 - 1,
    }
    samples: list[float] = []
    with torch.inference_mode():
        for i in range(reps + 10):
            t0 = time.perf_counter()
            actions = policy.diffusion.generate_actions(batch)
            dt = time.perf_counter() - t0
            if i >= 10:
                samples.append(dt)
    assert tuple(actions.shape) == (1, policy.config.n_action_steps, 3), actions.shape
    out = summarise(samples)
    out.update(
        {
            "obs": obs_mode,
            "num_inference_steps": inference_steps,
            "chunk_shape": list(actions.shape),
            "n_params": int(sum(p.numel() for p in policy.parameters())),
            "weights": "random",
            "path": "DiffusionModel.generate_actions (model only)",
        }
    )
    return out


def time_interleaved(obs_mode: str, reps: int, step_options: tuple[int, ...] = (10, 8)) -> dict:
    """Alternate the DDIM step counts call by call in one process, so that every option
    sees the same background load. Records wall time and the CPU time of this thread
    (CPU time excludes the time the thread spent descheduled by other jobs)."""
    import torch

    env_dim = ENV_DIMS[obs_mode]
    torch.manual_seed(0)
    policy = build_policy(env_dim)
    n_obs = policy.config.n_obs_steps
    batch = {
        "observation.state": torch.rand(1, n_obs, 4) * 2 - 1,
        "observation.environment_state": torch.rand(1, n_obs, env_dim) * 2 - 1,
    }
    wall: dict[int, list[float]] = {s: [] for s in step_options}
    cpu: dict[int, list[float]] = {s: [] for s in step_options}
    with torch.inference_mode():
        for i in range(reps + 10):
            for steps in step_options:
                policy.diffusion.num_inference_steps = steps
                c0, t0 = time.thread_time(), time.perf_counter()
                policy.diffusion.generate_actions(batch)
                dt, dc = time.perf_counter() - t0, time.thread_time() - c0
                if i >= 10:
                    wall[steps].append(dt)
                    cpu[steps].append(dc)
    return {
        "obs": obs_mode,
        "path": "DiffusionModel.generate_actions (model only), step counts interleaved",
        "weights": "random",
        "by_num_inference_steps": {
            str(s): {"wall": summarise(wall[s]), "thread_cpu": summarise(cpu[s])} for s in step_options
        },
    }


def time_policy_runner(run_dir: str, obs_mode: str, n_steps: int) -> dict:
    from policies.infer import PolicyRunner

    rng = np.random.default_rng(0)
    runner = PolicyRunner(run_dir, obs_mode)
    n_action_steps = int(runner.policy.config.n_action_steps)
    runner.reset(seed=0)
    per_step: list[float] = []
    for _ in range(n_steps + n_action_steps):
        obs = {
            "state": np.array([0.5, 0.0, 0.2, 0.02], dtype=np.float32) + rng.normal(0, 1e-3, 4).astype(np.float32),
            "hole_estimate": np.array([0.5, 0.0], dtype=np.float32),
            "touch_taxels": rng.uniform(0, 1, 18).astype(np.float32),
            "wrist_ft": rng.normal(0, 1, 6).astype(np.float32),
        }
        t0 = time.perf_counter()
        action = runner.act(obs)
        per_step.append(time.perf_counter() - t0)
        assert action.shape == (3,) and action.dtype == np.float32 and np.all(np.isfinite(action))
    per_step = per_step[n_action_steps:]  # drop the first chunk cycle as warm-up
    chunk_calls = per_step[0::n_action_steps]
    queue_calls = [t for i, t in enumerate(per_step) if i % n_action_steps != 0]
    return {
        "obs": obs_mode,
        "run_dir": run_dir,
        "path": "PolicyRunner.act (normalise + select_action + un-normalise)",
        "num_inference_steps": int(runner.policy.diffusion.num_inference_steps),
        "n_action_steps": n_action_steps,
        "chunk_step": summarise(chunk_calls),
        "queued_step": summarise(queue_calls),
        "mean_per_control_step_ms": float(np.mean(per_step) * 1e3),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--run_dir", type=str, default=None)
    parser.add_argument("--obs", type=str, default="touch", choices=sorted(ENV_DIMS))
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--interleave", action="store_true", help="alternate 10 and 8 DDIM steps call by call")
    args = parser.parse_args()

    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(args.threads)
    import torch

    torch.set_num_threads(args.threads)
    import lerobot

    result: dict = {
        "what": "DDIM action-chunk inference time, CPU",
        "threads": args.threads,
        "torch_num_threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "lerobot": lerobot.__version__,
        "machine": platform.platform(),
        "note": "development machine shared with other jobs while this ran",
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if args.interleave:
        result["interleaved"] = [time_interleaved(obs_mode, args.reps) for obs_mode in ("touch", "notouch")]
        default_out = "bench_infer_interleaved.json"
    elif args.run_dir:
        result["policy_runner"] = time_policy_runner(args.run_dir, args.obs, n_steps=args.reps * 8)
        default_out = "bench_infer_runner.json"
    else:
        result["model_only"] = [
            time_model_only(obs_mode, args.reps, steps) for obs_mode in ("touch", "notouch") for steps in (10, 8)
        ]
        default_out = "bench_infer.json"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / (args.out or default_out)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print("wrote", out_path.as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
