"""Scripted expert tests (docs/PROTOCOL.md §4, §10.5).

The success-rate test uses seeds 30000-30019: disjoint from the demonstration seeds (0...),
the evaluation seeds (10000-10049) and the seeds the expert was tuned on (20000...).
"""
from __future__ import annotations

import inspect
import json

import numpy as np
import pytest

from tests.helpers import QA_SCRATCH, REPO_ROOT, make_env, require, require_attr

SUCCESS_SEEDS = [30_000 + i for i in range(20)]
RAW_DIR = REPO_ROOT / "data" / "raw"
RAW_ARRAY_DIMS = {"state": 4, "hole_estimate": 2, "touch_taxels": 18, "wrist_ft": 6,
                  "action_clean": 3, "action_executed": 3}  # docs/PROTOCOL.md §10.25
RAW_SCALARS = ("success", "seed", "sigma_mm", "steps")


def _expert_cls():
    return require_attr(require("expert.scripted"), ["ScriptedInsertionExpert"])


def _episode(seed: int, sigma_mm: float = 2.0, env=None, **expert_kwargs) -> dict:
    cls = _expert_cls()
    env = env or make_env(seed=seed, noise_sigma_mm=sigma_mm)
    expert = cls(seed=seed, **expert_kwargs)
    obs = env.reset(seed=seed)
    expert.reset()
    actions, info, steps = [], {}, 0
    for _ in range(300):
        action = expert.act(obs)
        actions.append(np.array(action, copy=True))
        obs, _, terminated, truncated, info = env.step(action)
        steps += 1
        if terminated or truncated:
            break
    return {"actions": actions, "info": info, "steps": steps}


@pytest.fixture(scope="module")
def one_episode() -> dict:
    return _episode(seed=30_100)


def test_constructor_signature():
    params = inspect.signature(_expert_cls().__init__).parameters
    assert "seed" in params
    assert "action_noise_mm" in params and params["action_noise_mm"].default == 0.0, (
        "docs/PROTOCOL.md §10.5: action noise is off by default"
    )


def test_action_format(one_episode):
    for i, action in enumerate(one_episode["actions"]):
        assert isinstance(action, np.ndarray), f"step {i}: {type(action).__name__}"
        assert action.shape == (3,), f"step {i}: shape {action.shape}"
        assert action.dtype == np.float32, f"step {i}: dtype {action.dtype}"
        assert np.all(np.isfinite(action)), f"step {i}: {action}"
        assert np.all(np.abs(action) <= 0.005 + 1e-6), f"step {i}: {action} exceeds the 5 mm action limit"


def test_episode_ends_within_300_steps_and_reports_outcome(one_episode):
    assert 1 <= one_episode["steps"] <= 300
    info = one_episode["info"]
    assert isinstance(info["success"], (bool, np.bool_))
    if info["success"]:
        assert info["insertion_depth_m"] >= 0.015
        assert info["contact_made"] or one_episode["steps"] < 300


def test_expert_is_deterministic_without_noise(one_episode):
    again = _episode(seed=30_100)
    assert again["steps"] == one_episode["steps"]
    np.testing.assert_array_equal(np.stack(again["actions"]), np.stack(one_episode["actions"]))


def test_action_noise_is_seeded_and_changes_actions(one_episode):
    noisy_a = _episode(seed=30_100, action_noise_mm=0.3)
    noisy_b = _episode(seed=30_100, action_noise_mm=0.3)
    assert noisy_a["steps"] == noisy_b["steps"]
    np.testing.assert_array_equal(np.stack(noisy_a["actions"]), np.stack(noisy_b["actions"]))
    n = min(5, noisy_a["steps"], one_episode["steps"])
    assert not np.array_equal(np.stack(noisy_a["actions"][:n]), np.stack(one_episode["actions"][:n]))


@pytest.mark.slow
def test_expert_success_rate_at_sigma_2mm_is_at_least_85_percent():
    env = make_env(seed=0, noise_sigma_mm=2.0)
    outcomes = {seed: bool(_episode(seed, env=env)["info"]["success"]) for seed in SUCCESS_SEEDS}
    successes = sum(outcomes.values())
    failed = [seed for seed, ok in outcomes.items() if not ok]
    QA_SCRATCH.mkdir(parents=True, exist_ok=True)
    (QA_SCRATCH / "expert_success_sigma2.json").write_text(json.dumps(
        {"sigma_mm": 2.0, "seeds": SUCCESS_SEEDS, "successes": successes, "n": 20, "failed_seeds": failed}, indent=2
    ))
    assert successes >= 17, f"expert succeeded on {successes}/20 seeds at sigma 2 mm; failed seeds {failed}"


# --------------------------------------------------------------------------- generated episodes
def _raw_files():
    files = sorted(RAW_DIR.glob("ep_*.npz"))
    if not files:
        pytest.skip("data/raw/ has no expert episodes yet (run make demos)")
    with np.load(files[0], allow_pickle=False) as npz:
        if "action" in npz.files and "action_clean" not in npz.files:
            pytest.skip("data/raw/ holds legacy episodes from before docs/PROTOCOL.md §10.25 (single executed "
                        "'action', no 'action_clean'); regenerate them with expert.generate")
    return files


def test_raw_episode_schema():
    seeds = []
    for path in _raw_files():
        with np.load(path, allow_pickle=False) as npz:
            keys = set(npz.files)
            missing = (set(RAW_ARRAY_DIMS) | set(RAW_SCALARS)) - keys
            assert not missing, f"{path.name} is missing {sorted(missing)}"
            steps = int(npz["steps"])
            assert 1 <= steps <= 300
            for key, dim in RAW_ARRAY_DIMS.items():
                arr = npz[key]
                assert arr.shape == (steps, dim), f"{path.name}: {key} has shape {arr.shape}, steps={steps}"
                assert arr.dtype == np.float32, f"{path.name}: {key} dtype {arr.dtype}"
                assert np.all(np.isfinite(arr)), f"{path.name}: {key} has non-finite values"
            assert npz["success"].shape == () and npz["seed"].shape == () and npz["sigma_mm"].shape == ()
            assert float(npz["sigma_mm"]) == 2.0, f"{path.name}: demonstrations are generated at sigma 2 mm"
            assert np.ptp(npz["hole_estimate"], axis=0).max() == 0.0, "the hole estimate is fixed within an episode"
            seeds.append(int(npz["seed"]))
    assert len(seeds) == len(set(seeds)), "two raw episodes share a seed"
    assert not [s for s in seeds if 10_000 <= s < 10_050], "a demonstration uses an evaluation seed"


def test_raw_summary_counts_every_episode_including_failures():
    files = _raw_files()
    summary_path = RAW_DIR / "summary.json"
    assert summary_path.exists(), "data/raw/summary.json is missing"
    summary = json.loads(summary_path.read_text())
    successes = 0
    for path in files:
        with np.load(path, allow_pickle=False) as npz:
            successes += int(bool(npz["success"]))
    assert summary["n"] == len(files), "failed episodes must be kept on disk (docs/PROTOCOL.md §4)"
    assert summary["successes"] == successes
    assert summary["success_rate"] == pytest.approx(successes / len(files))
