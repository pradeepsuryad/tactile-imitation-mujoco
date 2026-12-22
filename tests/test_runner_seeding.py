"""Policy runner seeding (docs/PROTOCOL.md §10.11): the same `reset(seed)` gives the same Diffusion
Policy actions, also after another seed was used in between and in a freshly loaded runner.
Needs a trained checkpoint (real or scratch), so it is marked slow."""
from __future__ import annotations

import numpy as np
import pytest

from tests.helpers import fake_obs, find_checkpoints, require, require_attr

N_STEPS = 20


def _rollout(runner, seed: int, observations) -> np.ndarray:
    runner.reset(seed=seed)
    return np.stack([np.asarray(runner.act(o), dtype=np.float64).reshape(-1) for o in observations])


@pytest.mark.slow
def test_same_reset_seed_gives_same_diffusion_actions():
    infer = require("policies.infer")
    runner_cls = require_attr(infer, ["PolicyRunner"])
    checkpoints = [(mode, path) for policy, mode, path in find_checkpoints() if policy == "diffusion"]
    if not checkpoints:
        pytest.skip("no Diffusion Policy checkpoint under runs/ yet")
    rng = np.random.default_rng(0)
    observations = [fake_obs(rng) for _ in range(N_STEPS)]
    for mode, run_dir in checkpoints:
        runner = runner_cls(str(run_dir), mode)
        first = _rollout(runner, 10_000, observations)
        _rollout(runner, 10_001, observations)              # a different seed in between
        again = _rollout(runner, 10_000, observations)
        np.testing.assert_array_equal(first, again, err_msg=f"{run_dir.name}: same seed, different actions")
        fresh = _rollout(runner_cls(str(run_dir), mode), 10_000, observations)
        np.testing.assert_array_equal(first, fresh, err_msg=f"{run_dir.name}: fresh runner, different actions")
        assert np.all(np.isfinite(first))
