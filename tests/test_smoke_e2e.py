"""End-to-end smoke test: 5 expert episodes -> both datasets -> 30 training steps per policy
type -> 2 evaluation episodes per policy, in under 3 minutes.

Everything is written under runs/_scratch/ (ignored by git); nothing may land in results/.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest

from tests.helpers import (
    QA_SCRATCH,
    REPO_ROOT,
    fake_obs,
    find_checkpoints,
    require,
    require_attr,
    require_menagerie,
)

pytestmark = pytest.mark.slow

WORK = QA_SCRATCH / "e2e"
TIME_LIMIT_S = 180.0
RUNS = (("act", "touch", "_qa_e2e_act_touch"), ("diffusion", "notouch", "_qa_e2e_diffusion_notouch"))
RECORD_FIELDS = (
    "sigma_mm", "eval_seed", "success", "steps", "time_s", "insertion_depth_m",
    "peak_wrist_force_n", "force_violation", "contact_made", "failure_mode",
)
FAILURE_MODES = {"none", "no_contact", "stuck_on_surface", "jammed", "timeout_searching", "diverged"}


def _run(args: list[str], timeout: float) -> str:
    proc = subprocess.run(
        [sys.executable, "-m", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout
    )
    tail = (proc.stdout + "\n" + proc.stderr)[-3000:]
    assert proc.returncode == 0, f"`python -m {' '.join(args)}` exited with {proc.returncode}:\n{tail}"
    return proc.stdout


def _results_files() -> set[str]:
    root = REPO_ROOT / "results"
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} if root.exists() else set()


def test_pipeline_end_to_end_in_under_three_minutes():
    require_menagerie()
    for module in ("sim.env", "expert.generate", "data.build_datasets", "policies.train", "policies.infer",
                   "eval.rollout"):
        require(module)
    runner_cls = require_attr(require("policies.infer"), ["PolicyRunner"])
    run_episode = require_attr(require("eval.rollout"), ["run_episode"])
    resolve_run_dir = require_attr(require("policies.train"), ["resolve_run_dir"])

    results_before = _results_files()
    if WORK.exists():
        shutil.rmtree(WORK)
    raw_dir, data_root = WORK / "raw", WORK / "datasets"
    raw_rel, data_rel = raw_dir.relative_to(REPO_ROOT).as_posix(), data_root.relative_to(REPO_ROOT).as_posix()
    timings: dict[str, float] = {}
    start = time.perf_counter()

    # 1. Five expert episodes (seeds 40000-40004, disjoint from demonstrations and evaluation).
    t0 = time.perf_counter()
    _run(["expert.generate", "--n_episodes", "5", "--sigma_mm", "2", "--workers", "2",
          "--out", raw_rel, "--seed_base", "40000"], timeout=150)
    timings["generate"] = time.perf_counter() - t0
    episodes = sorted(raw_dir.glob("ep_*.npz"))
    assert len(episodes) == 5, "every episode must be written, including failures"
    n_success = sum(bool(np.load(p)["success"]) for p in episodes)
    assert n_success >= 2, f"only {n_success}/5 expert episodes succeeded; too few to build a dataset"

    # 2. Both dataset variants from those episodes.
    t0 = time.perf_counter()
    _run(["data.build_datasets", "--raw_dir", raw_rel, "--out_root", data_rel, "--name_prefix", "qa_",
          "--manifest", f"{data_rel}/manifest.json", "--overwrite"], timeout=150)
    timings["datasets"] = time.perf_counter() - t0
    manifest = json.loads((data_root / "manifest.json").read_text())
    assert manifest["all_checks_passed"] is True
    assert manifest["counts"]["used"] == n_success
    # The trainer reads the split from data/manifest.json or from a split.json next to the
    # dataset. This scratch build has its manifest elsewhere, so hand the builder's split over
    # through split.json (same episode ids, nothing recomputed here).
    for obs in ("touch", "notouch"):
        (data_root / f"qa_{obs}" / "split.json").write_text(json.dumps(manifest["split"]))

    # 3. Thirty training steps for each policy type.
    for policy, obs, run_name in RUNS:
        t0 = time.perf_counter()
        _run(["policies.train", "--policy", policy, "--obs", obs, "--seed", "0", "--steps", "30",
              "--threads", "2", "--dataset_root", f"{data_rel}/qa_{obs}", "--run_name", run_name], timeout=170)
        timings[f"train_{policy}"] = time.perf_counter() - t0
        metrics = json.loads((REPO_ROOT / resolve_run_dir(run_name) / "train_metrics.json").read_text())
        for key in ("run", "policy", "obs", "seed", "steps", "wall_s", "final_train_loss", "val_loss", "framework"):
            assert key in metrics, f"training metrics are missing {key!r} (docs/PROTOCOL.md §6)"
        assert metrics["steps"] == 30 and metrics["policy"] == policy and metrics["obs"] == obs
        assert np.isfinite(metrics["final_train_loss"])
        assert metrics["framework"].startswith(("lerobot-", "fallback-"))

    # 4. Two evaluation episodes per policy, on the first two evaluation seeds.
    t0 = time.perf_counter()
    for policy, obs, run_name in RUNS:
        runner = runner_cls(str(REPO_ROOT / resolve_run_dir(run_name)), obs)
        for eval_seed in (10_000, 10_001):
            record = run_episode(runner, eval_seed, 2.0, meta={"run": run_name, "policy": policy, "obs": obs, "seed": 0})
            for field in RECORD_FIELDS:
                assert field in record, f"episode record is missing {field!r} (docs/PROTOCOL.md §8)"
            assert record["eval_seed"] == eval_seed and record["sigma_mm"] == 2
            assert 1 <= record["steps"] <= 300
            assert record["time_s"] == pytest.approx(record["steps"] / 20)
            assert record["failure_mode"] in FAILURE_MODES
            assert bool(record["success"]) == (record["failure_mode"] == "none")
            assert "true_hole_xy" not in record
            json.dumps(record)  # must be serialisable
    timings["evaluate"] = time.perf_counter() - t0

    total = time.perf_counter() - start
    (WORK / "timings.json").write_text(json.dumps({"total_s": total, **timings}, indent=2))
    leaked = sorted(f for f in _results_files() - results_before if "_qa_" in f or "_scratch" in f)
    assert not leaked, f"the smoke test wrote into results/: {leaked}"
    assert total < TIME_LIMIT_S, f"end-to-end smoke took {total:.0f} s (limit 180 s): {timings}"


# --------------------------------------------------------------------------- docs/PROTOCOL.md §10.11
def _seeded_rollout(runner, seed: int, n_steps: int = 20) -> np.ndarray:
    """Fixed observations, so only the runner's seed can change the actions."""
    rng = np.random.default_rng(99)
    runner.reset(seed=seed)
    return np.stack([runner.act(fake_obs(rng)) for _ in range(n_steps)])


def test_diffusion_runner_is_reproducible_per_seed_and_differs_across_seeds():
    """Runs after the pipeline test above, so a diffusion smoke checkpoint exists.

    Twenty steps cover three sampled action chunks (n_action_steps 8)."""
    import torch

    runner_cls = require_attr(require("policies.infer"), ["PolicyRunner"])
    checkpoints = [c for c in find_checkpoints() if c[0] == "diffusion"]
    if not checkpoints:
        pytest.skip("no diffusion checkpoint under runs/ (the pipeline smoke test creates one)")
    for _, mode, run_dir in checkpoints:
        runner = runner_cls(str(run_dir), mode)
        first = _seeded_rollout(runner, seed=10_000)
        torch.rand(7)                                    # disturb the global generator in between
        other = _seeded_rollout(runner, seed=10_001)
        again = _seeded_rollout(runner, seed=10_000)
        np.testing.assert_array_equal(first, again, err_msg=f"{run_dir.name}: same seed, different actions")
        assert not np.array_equal(first, other), f"{run_dir.name}: seeds 10000 and 10001 give identical actions"
        fresh = _seeded_rollout(runner_cls(str(run_dir), mode), seed=10_000)
        np.testing.assert_array_equal(first, fresh, err_msg=f"{run_dir.name}: a newly loaded runner differs")
