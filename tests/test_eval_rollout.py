"""Evaluation rollout tests (docs/PROTOCOL.md §8, §10.11), on the real env with stand-in policies."""
from __future__ import annotations

import json

import numpy as np

from tests.helpers import OBS_SPEC, require, require_attr, require_menagerie

CONTRACT_FIELDS = (
    "sigma_mm", "eval_seed", "success", "steps", "time_s", "insertion_depth_m",
    "peak_wrist_force_n", "force_violation", "contact_made", "failure_mode",
)


class RecordingPolicy:
    """A stand-in with the PolicyRunner interface that records how it is called."""

    def __init__(self):
        self.reset_calls: list[dict] = []
        self.act_keys: list[set[str]] = []

    def reset(self, seed: int | None = None) -> None:
        self.reset_calls.append({"seed": seed})

    def act(self, obs: dict) -> np.ndarray:
        self.act_keys.append(set(obs))
        return np.array([0.0, 0.0, 0.001], dtype=np.float32)


def _run_episode():
    require_menagerie()
    require("sim.env")
    return require_attr(require("eval.rollout"), ["run_episode"])


def test_evaluation_seeds_the_policy_runner_with_the_eval_seed():
    """docs/PROTOCOL.md §10.11: evaluation calls `runner.reset(seed=eval_seed)` once per episode."""
    run_episode = _run_episode()
    policy = RecordingPolicy()
    run_episode(policy, 10_003, 2.0, max_steps=4)
    assert policy.reset_calls == [{"seed": 10_003}], f"reset calls: {policy.reset_calls}"
    assert len(policy.act_keys) == 4


def test_evaluation_gives_the_policy_the_observation_only():
    run_episode = _run_episode()
    policy = RecordingPolicy()
    record = run_episode(policy, 10_004, 2.0, max_steps=4)
    assert all(keys == set(OBS_SPEC) for keys in policy.act_keys), policy.act_keys
    for field in CONTRACT_FIELDS:
        assert field in record, f"record is missing {field!r}"
    assert "true_hole_xy" not in record
    assert record["steps"] == 4 and record["eval_seed"] == 10_004
    json.dumps(record)


def test_same_eval_seed_gives_the_same_scene_for_two_policies_and_a_reused_env():
    """Paired episodes: the hole estimate and the estimate error depend on the eval seed only,
    not on the policy or on what the environment did before."""
    run_episode = _run_episode()
    make_env = require_attr(require("eval.rollout"), ["make_env"])

    class Still(RecordingPolicy):
        def act(self, obs):
            self.first = getattr(self, "first", obs["hole_estimate"].copy())
            return np.zeros(3, dtype=np.float32)

    a, b, c = RecordingPolicy(), Still(), Still()
    env = make_env(10_005, 2.0)
    rec_a = run_episode(a, 10_005, 2.0, env=env, max_steps=6)
    run_episode(RecordingPolicy(), 10_006, 2.0, env=env, max_steps=6)      # a different episode in between
    rec_b = run_episode(b, 10_005, 2.0, env=env, max_steps=6)
    rec_c = run_episode(c, 10_005, 2.0, max_steps=6)                       # fresh env
    assert rec_a["estimate_error_mm"] == rec_b["estimate_error_mm"] == rec_c["estimate_error_mm"]
    np.testing.assert_array_equal(b.first, c.first)
    assert rec_b["peak_wrist_force_n"] == rec_c["peak_wrist_force_n"]
    assert rec_b["insertion_depth_m"] == rec_c["insertion_depth_m"]


def test_scripted_expert_runs_through_the_same_rollout():
    """The expert reference is evaluated through the same code path as the policies."""
    run_episode = _run_episode()
    expert_cls = require_attr(require("expert.scripted"), ["ScriptedInsertionExpert"])
    record = run_episode(expert_cls(seed=10_000), 10_000, 2.0, max_steps=5)
    assert record["steps"] == 5
