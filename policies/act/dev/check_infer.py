"""Development check of ``policies.infer.PolicyRunner`` on smoke checkpoints.

Usage: python policies/act/dev/check_infer.py RUN_DIR:OBS_MODE [RUN_DIR:OBS_MODE ...]

The checkpoints come from short runs on the synthetic (random-valued) datasets, so the
actions carry no meaning; only the mechanics are checked: loading, shapes, clip range,
queue reset, reproducibility with a seed, and rejection of a wrong obs mode.
"""

from __future__ import annotations

import sys
import time

import numpy as np

from policies.infer import ACTION_LIMIT_M, PolicyRunner


def fake_obs(rng: np.random.Generator) -> dict:
    return {
        "state": np.array([0.5, 0.0, 0.15, 0.02], dtype=np.float32) + rng.normal(0, 0.005, 4).astype(np.float32),
        "hole_estimate": np.array([0.5, 0.0], dtype=np.float32) + rng.normal(0, 0.005, 2).astype(np.float32),
        "touch_taxels": np.abs(rng.normal(0, 1.0, 18)).astype(np.float32),
        "wrist_ft": rng.normal(0, 2.0, 6).astype(np.float32),
        # A key the runner must never read:
        "true_hole_xy": np.array([np.nan, np.nan], dtype=np.float32),
    }


def rollout(runner: PolicyRunner, seed: int, n_steps: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    runner.reset(seed=seed)
    actions = []
    for _ in range(n_steps):
        action = runner.act(fake_obs(rng))
        assert action.shape == (3,), action.shape
        assert action.dtype == np.float32, action.dtype
        assert np.all(np.isfinite(action))
        assert np.all(np.abs(action) <= ACTION_LIMIT_M + 1e-9), action
        actions.append(action)
    return np.stack(actions)


def check(run_dir: str, obs_mode: str) -> bool:
    ok = True
    t0 = time.perf_counter()
    runner = PolicyRunner(run_dir, obs_mode)
    load_s = time.perf_counter() - t0
    n_steps = 45
    t0 = time.perf_counter()
    a1 = rollout(runner, seed=10_000, n_steps=n_steps)
    step_ms = (time.perf_counter() - t0) / n_steps * 1e3
    a2 = rollout(runner, seed=10_000, n_steps=n_steps)
    a3 = rollout(runner, seed=10_001, n_steps=n_steps)
    reproducible = bool(np.array_equal(a1, a2))
    differs = not np.array_equal(a1, a3)
    ok &= reproducible and differs

    # A leftover queue must not survive reset(): act once, reset, and compare with a fresh start.
    runner.reset(seed=7)
    first = runner.act(fake_obs(np.random.default_rng(1)))
    runner.act(fake_obs(np.random.default_rng(2)))
    runner.reset(seed=7)
    again = runner.act(fake_obs(np.random.default_rng(1)))
    reset_ok = bool(np.array_equal(first, again))
    ok &= reset_ok

    other = "notouch" if obs_mode == "touch" else "touch"
    try:
        PolicyRunner(run_dir, other)
        mismatch_rejected = False
    except ValueError:
        mismatch_rejected = True
    ok &= mismatch_rejected

    print(
        f"{'PASS' if ok else 'FAIL'} {run_dir} type={runner.policy_type} obs={obs_mode} "
        f"load_s={load_s:.2f} mean_act_ms={step_ms:.2f} shape={a1.shape[1:]} "
        f"max_abs={np.abs(a1).max():.5f} reproducible={reproducible} seed_or_obs_changes_output={differs} "
        f"reset_clears_queues={reset_ok} wrong_obs_mode_rejected={mismatch_rejected}"
    )
    return ok


def main() -> int:
    results = []
    for spec in sys.argv[1:]:
        run_dir, obs_mode = spec.rsplit(":", 1)
        try:
            results.append(check(run_dir, obs_mode))
        except Exception as exc:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            print(f"FAIL {run_dir}: {type(exc).__name__}: {exc}")
            results.append(False)
    print("RESULT", "PASS" if results and all(results) else "FAIL")
    return 0 if results and all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
