"""Clean action labels, DART-style (docs/PROTOCOL.md §10.25).

* Execution is unchanged: the action sent to the simulator is still what ``expert.act`` returns.
* Raw episodes keep both ``action_clean`` and ``action_executed``; they differ when the
  data-collection noise is on and are identical when it is off.
* The dataset ``action`` is ``action_clean``; ``--audit_env`` replays ``action_executed``.
* No new field carries the true hole position.

Seeds 50000 and up only: disjoint from the demonstrations (0...), the evaluation seeds
(10000-10049), the expert tuning seeds (20000...) and the QA seeds (30000..., 40000...).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from data import audit, build_datasets, schema
from expert.rollout import run_episode, run_many
from expert.scripted import OBS_KEYS, ExpertParams, ScriptedInsertionExpert
from sim.constants import ACTION_LIMIT_M
from tests.helpers import make_env

SEED = 50_200
NOISE_MM = 0.3


@pytest.fixture(scope="module")
def env():
    return make_env(seed=0, noise_sigma_mm=2.0)


@pytest.fixture(scope="module")
def raw_dir(tmp_path_factory) -> Path:
    """Three full expert episodes written by the real rollout path (noise on)."""
    out = tmp_path_factory.mktemp("dart_raw")
    rows = run_many([SEED + i for i in range(3)], 2.0, NOISE_MM, ExpertParams(), workers=1, out_dir=str(out))
    assert all(r["success"] for r in rows), "the expert must succeed on these scratch seeds for the dataset test"
    return out


@pytest.fixture(scope="module")
def built(raw_dir, tmp_path_factory) -> tuple[dict, Path]:
    out = tmp_path_factory.mktemp("dart_data")
    manifest = build_datasets.build(raw_dir=raw_dir, out_root=out, name_prefix="_dart_", fmt="npz",
                                    overwrite=True, audit_env=True)
    return manifest, out


def _reference_rollout(env, seed: int, noise_mm: float) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Today's execution: send exactly what ``expert.act`` returns, record observations."""
    expert = ScriptedInsertionExpert(seed=seed, action_noise_mm=noise_mm)
    obs = env.reset(seed=seed)
    expert.reset()
    actions, rec = [], {k: [] for k in OBS_KEYS}
    for _ in range(300):
        action = expert.act(obs)
        for k in OBS_KEYS:
            rec[k].append(np.asarray(obs[k], dtype=np.float32).copy())
        actions.append(np.asarray(action, dtype=np.float32).copy())
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    return np.stack(actions), {k: np.stack(v) for k, v in rec.items()}


# --------------------------------------------------------------------------- execution
def test_executed_actions_and_observations_are_unchanged(env):
    ref_actions, ref_obs = _reference_rollout(env, SEED, NOISE_MM)
    ep = run_episode(env, ScriptedInsertionExpert(seed=SEED, action_noise_mm=NOISE_MM), SEED)
    assert ep["action_executed"].dtype == np.float32
    assert ep["action_executed"].tobytes() == ref_actions.tobytes()
    for k in OBS_KEYS:
        assert ep[k].tobytes() == ref_obs[k].tobytes(), k


def test_clean_differs_from_executed_when_noise_is_on(env):
    ep = run_episode(env, ScriptedInsertionExpert(seed=SEED, action_noise_mm=NOISE_MM), SEED)
    clean, executed = ep["action_clean"], ep["action_executed"]
    assert clean.shape == executed.shape and clean.dtype == np.float32
    noisy = np.any(clean != executed, axis=1)
    assert noisy.sum() > 0.2 * len(noisy), "the collection noise must show in the executed action"
    assert not noisy.all(), "INSERT steps carry no collection noise, so some frames must be identical"
    assert np.all(np.abs(clean) <= ACTION_LIMIT_M) and np.all(np.abs(executed) <= ACTION_LIMIT_M)
    # The difference is the injected noise: zero mean scale of 0.3 mm, never a large offset.
    diff = (executed[noisy].astype(np.float64) - clean[noisy]) * 1e3
    assert 0.1 < diff.std() < 0.6 and np.abs(diff).max() < 2.0


def test_clean_equals_executed_when_noise_is_off(env):
    ep = run_episode(env, ScriptedInsertionExpert(seed=SEED + 50, action_noise_mm=0.0), SEED + 50)
    assert ep["action_clean"].tobytes() == ep["action_executed"].tobytes()


# --------------------------------------------------------------------------- raw files
def test_raw_files_store_both_actions_and_no_truth(raw_dir):
    for path in sorted(raw_dir.glob("ep_*.npz")):
        with np.load(path, allow_pickle=False) as npz:
            keys = set(npz.files)
            assert {"action_clean", "action_executed"} <= keys
            assert "action" not in keys, "the ambiguous legacy 'action' array must not be written"
            assert not [k for k in keys if "true" in k or ("hole" in k and k != "hole_estimate")], keys
            steps = int(npz["steps"])
            for k in ("action_clean", "action_executed"):
                assert npz[k].shape == (steps, 3) and npz[k].dtype == np.float32
            assert np.any(npz["action_clean"] != npz["action_executed"])


def test_action_fields_do_not_carry_the_true_hole_position(raw_dir, env):
    for path in sorted(raw_dir.glob("ep_*.npz")):
        with np.load(path, allow_pickle=False) as npz:
            seed = int(npz["seed"])
            env.reset(seed=seed)
            _, _, _, _, info = env.step(np.zeros(3, dtype=np.float32))
            truth = np.asarray(info["true_hole_xy"], dtype=np.float64)
            for k in ("action_clean", "action_executed"):
                arr = npz[k].astype(np.float64)
                for j in range(arr.shape[1]):
                    for value in (*truth, *(truth * 1e3)):
                        assert np.mean(np.abs(arr[:, j] - value) <= 1e-7 * max(1.0, abs(value))) < 0.5, (k, j)


def test_legacy_raw_file_is_rejected(raw_dir, tmp_path):
    src = sorted(raw_dir.glob("ep_*.npz"))[0]
    with np.load(src, allow_pickle=False) as npz:
        legacy = {k: npz[k] for k in npz.files if k not in ("action_clean", "action_executed")}
        legacy["action"] = npz["action_executed"]
    np.savez(tmp_path / "ep_00000.npz", **legacy)
    ep, reason = build_datasets.load_raw_episode(tmp_path / "ep_00000.npz")
    assert ep is None and "legacy" in reason


# --------------------------------------------------------------------------- datasets
def test_dataset_action_is_action_clean(built, raw_dir):
    manifest, out = built
    assert manifest["all_checks_passed"] is True
    assert manifest["action_label"] == "clean" == schema.ACTION_LABEL
    raws = [np.load(raw_dir / ep["raw_file"]) for ep in manifest["episodes"]]
    clean = np.concatenate([r["action_clean"] for r in raws])
    executed = np.concatenate([r["action_executed"] for r in raws])
    for mode in schema.OBS_MODES:
        columns = build_datasets.read_npz_columns(out / f"_dart_{mode}")
        np.testing.assert_array_equal(columns[schema.ACTION_KEY], clean)
        assert not np.array_equal(columns[schema.ACTION_KEY], executed)


def test_manifest_has_no_true_hole_values(built):
    manifest, _ = built
    text = json.dumps(manifest)
    assert "true_hole_xy\":" not in text.replace(" ", "")


def test_audit_replays_the_executed_action(built):
    manifest, _ = built
    replay = manifest["leak_audit"]["replay"]
    assert replay["replayed_action"] == "action_executed"
    assert replay["episodes_replayed"] == manifest["counts"]["used"] == replay["episodes_reproduced"]
    assert replay["max_abs_obs_diff"] == 0.0
    assert manifest["checks"]["audit_replay_executed_reproduces_all"] is True


def test_audit_replay_fails_on_the_clean_action(raw_dir):
    """Negative control: stepping the clean labels does not reproduce a noisy episode, so the
    audit really depends on replaying ``action_executed``."""
    episodes, _ = build_datasets.load_raw_dir(raw_dir)
    good = audit.replay_executed(episodes)
    assert good["episodes_not_reproduced"] == 0
    for ep in episodes:
        ep.arrays["action_executed"] = ep.arrays["action_clean"].copy()
    bad = audit.replay_executed(episodes)
    assert bad["episodes_not_reproduced"] == len(episodes)
