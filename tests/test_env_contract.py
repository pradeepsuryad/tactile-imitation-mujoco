"""Environment contract tests (docs/PROTOCOL.md §1, §2, §10.2-10.4)."""
from __future__ import annotations

import numpy as np
import pytest

from tests.helpers import (
    INFO_KEYS,
    OBS_SPEC,
    first_info,
    make_env,
    mj_handles,
    obs_vector,
    require,
    zero_action,
)


def _assert_obs_contract(obs: dict) -> None:
    assert isinstance(obs, dict)
    assert set(obs) == set(OBS_SPEC), f"obs keys {sorted(obs)} != contract {sorted(OBS_SPEC)}"
    for key, shape in OBS_SPEC.items():
        value = obs[key]
        assert isinstance(value, np.ndarray), f"obs[{key!r}] is {type(value).__name__}"
        assert value.shape == shape, f"obs[{key!r}] shape {value.shape} != {shape}"
        assert value.dtype == np.float32, f"obs[{key!r}] dtype {value.dtype} != float32"
        assert np.all(np.isfinite(value)), f"obs[{key!r}] has non-finite values"


# --------------------------------------------------------------------------- constants
def test_shared_constants_match_contract():
    c = require("sim.constants")
    assert c.CONTROL_HZ == 20
    assert c.PHYSICS_SUBSTEPS == 25
    assert c.ACTION_LIMIT_M == pytest.approx(0.005)
    assert c.MAX_STEPS == 300
    assert c.PEG_RADIUS_M == pytest.approx(0.010)
    assert c.PEG_LENGTH_M == pytest.approx(0.060)
    assert c.CLEARANCE_M == pytest.approx(0.0005)
    assert c.HOLE_DEPTH_M == pytest.approx(0.030)
    assert tuple(c.HOLE_NOMINAL_XY) == pytest.approx((0.50, 0.00))
    assert c.HOLE_XY_RANGE_M == pytest.approx(0.010)
    assert c.SUCCESS_DEPTH_M == pytest.approx(0.015)
    assert c.FORCE_LIMIT_N == pytest.approx(60.0)
    assert c.CONTROLLER_FORCE_LIMIT_N == pytest.approx(40.0)
    assert isinstance(c.HOLE_TOP_Z_M, float)
    assert isinstance(c.PEG_BOTTOM_BELOW_EE_M, float)


# --------------------------------------------------------------------------- obs / step / info
def test_reset_obs_keys_shapes_dtypes():
    env = make_env(seed=0)
    _assert_obs_contract(env.reset())


def test_step_signature_and_info_fields():
    env = make_env(seed=1)
    env.reset()
    out = env.step(zero_action())
    assert isinstance(out, tuple) and len(out) == 5
    obs, reward, terminated, truncated, info = out
    _assert_obs_contract(obs)
    assert isinstance(reward, float)
    assert isinstance(terminated, (bool, np.bool_))
    assert isinstance(truncated, (bool, np.bool_))
    assert isinstance(info, dict)
    for key in INFO_KEYS:
        assert key in info, f"info is missing {key!r}"
    assert isinstance(info["success"], (bool, np.bool_))
    assert isinstance(info["force_violation"], (bool, np.bool_))
    assert isinstance(info["contact_made"], (bool, np.bool_))
    assert isinstance(info["insertion_depth_m"], (float, np.floating))
    assert isinstance(info["peak_wrist_force_n"], (float, np.floating))
    assert np.asarray(info["true_hole_xy"]).shape == (2,)
    # Free space, one step after reset: no success, reward 0, nothing terminal.
    assert not info["success"] and reward == 0.0
    assert not terminated and not truncated
    assert not info["force_violation"]


def test_reward_and_terminated_track_success():
    env = make_env(seed=2)
    env.reset()
    for _ in range(10):
        _, reward, terminated, _, info = env.step(zero_action())
        assert reward == (1.0 if info["success"] else 0.0)
        assert bool(terminated) == bool(info["success"])


def test_truncation_at_max_steps():
    env = make_env(seed=3, max_steps=5)
    env.reset()
    flags = []
    for _ in range(5):
        _, _, terminated, truncated, _ = env.step(zero_action())
        flags.append((bool(terminated), bool(truncated)))
    assert [t for _, t in flags] == [False, False, False, False, True]
    assert not any(t for t, _ in flags)


def test_default_max_steps_is_300():
    env = make_env(seed=3)
    env.reset()
    truncated_at = None
    for i in range(1, 301):
        _, _, terminated, truncated, _ = env.step(zero_action())
        assert not terminated, "zero actions in free space must not succeed"
        if truncated:
            truncated_at = i
            break
    assert truncated_at == 300


def test_peak_wrist_force_is_running_max():
    env = make_env(seed=4)
    obs = env.reset()
    rng = np.random.default_rng(0)
    previous = 0.0
    for _ in range(30):
        action = rng.uniform(-0.005, 0.005, size=3).astype(np.float32)
        action[2] = abs(action[2])  # stay in free space
        obs, _, _, _, info = env.step(action)
        force = float(np.linalg.norm(obs["wrist_ft"][:3]))
        assert info["peak_wrist_force_n"] >= previous - 1e-9
        assert info["peak_wrist_force_n"] >= force - 1e-4
        previous = float(info["peak_wrist_force_n"])


# --------------------------------------------------------------------------- timing
def test_physics_timestep_and_25_substeps():
    env = make_env(seed=5)
    env.reset()
    model, data = mj_handles(env)
    assert model.opt.timestep == pytest.approx(0.002)
    for _ in range(3):
        t0 = float(data.time)
        env.step(zero_action())
        assert float(data.time) - t0 == pytest.approx(25 * 0.002, abs=1e-9)


# --------------------------------------------------------------------------- action handling
def test_action_is_clipped_to_5mm():
    big = np.array([0.05, -0.05, 0.05], dtype=np.float32)
    clipped = np.array([0.005, -0.005, 0.005], dtype=np.float32)
    env_a, env_b = make_env(seed=6), make_env(seed=6)
    obs_a, obs_b = env_a.reset(), env_b.reset()
    start = obs_a["state"][:3].copy()
    for _ in range(8):
        obs_a, *_ = env_a.step(big)
        obs_b, *_ = env_b.step(clipped)
        # float32(0.005) is 1.1e-10 below the float64 limit the clip returns, so the two runs
        # agree to rounding, not bit for bit. Without the clip they would differ by 45 mm a step.
        np.testing.assert_allclose(obs_vector(obs_a), obs_vector(obs_b), rtol=0, atol=1e-5)
    moved = np.abs(obs_a["state"][:3] - start)
    # 8 steps at the 5 mm limit: at most 40 mm per axis (plus a little overshoot), and it did move.
    assert np.all(moved <= 0.040 + 0.002), f"moved {moved} m per axis, more than the clip allows"
    assert np.all(moved >= 0.015), f"moved only {moved} m per axis in 8 full-scale steps"


def test_step_does_not_modify_the_callers_action():
    env = make_env(seed=6)
    env.reset()
    action = np.array([0.05, -0.05, 0.05], dtype=np.float32)
    before = action.copy()
    env.step(action)
    np.testing.assert_array_equal(action, before)


def test_action_moves_the_end_effector_as_commanded():
    """Five 2 mm steps in +x then five zero steps: the end effector lands within 1 mm of +10 mm."""
    env = make_env(seed=7)
    obs = env.reset()
    start = obs["state"][:3].copy()
    for _ in range(5):
        obs, *_ = env.step(np.array([0.002, 0.0, 0.0], dtype=np.float32))
    for _ in range(5):
        obs, *_ = env.step(zero_action())
    error = obs["state"][:3] - (start + np.array([0.010, 0.0, 0.0]))
    assert np.linalg.norm(error) < 1e-3, f"tracking error {error} m after settling"


# --------------------------------------------------------------------------- determinism
def _rollout(env, n_steps: int, seed_for_reset: int | None = None) -> np.ndarray:
    rng = np.random.default_rng(123)
    obs = env.reset() if seed_for_reset is None else env.reset(seed=seed_for_reset)
    rows = [obs_vector(obs)]
    for _ in range(n_steps):
        action = rng.uniform(-0.006, 0.006, size=3).astype(np.float32)
        obs, *_ = env.step(action)
        rows.append(obs_vector(obs))
    return np.stack(rows)


def test_same_seed_gives_identical_obs_over_50_steps():
    a = _rollout(make_env(seed=11), 50)
    b = _rollout(make_env(seed=11), 50)
    np.testing.assert_array_equal(a, b)


def test_reset_with_seed_is_reproducible_on_a_used_env():
    fresh = _rollout(make_env(seed=98), 50, seed_for_reset=12)
    env = make_env(seed=99)
    _rollout(env, 20)  # dirty the env first
    again = _rollout(env, 50, seed_for_reset=12)
    np.testing.assert_array_equal(fresh, again)


def test_different_seeds_give_different_holes():
    truths, estimates = [], []
    for seed in (21, 22, 23):
        env = make_env(seed=seed)
        obs = env.reset()
        estimates.append(obs["hole_estimate"].copy())
        truths.append(np.asarray(first_info(env)["true_hole_xy"], dtype=np.float64))
    assert len({tuple(np.round(t, 9)) for t in truths}) == 3
    assert len({tuple(np.round(e, 9)) for e in estimates}) == 3


# --------------------------------------------------------------------------- hole randomisation
@pytest.fixture(scope="module")
def reset_samples():
    """True hole xy and estimate over 30 resets at sigma 2 mm and 4 mm (one env per sigma)."""
    out = {}
    for sigma in (2.0, 4.0):
        env = make_env(seed=1000 + int(sigma), noise_sigma_mm=sigma)
        truth, estimate = [], []
        for i in range(30):
            obs = env.reset(seed=5000 + i)
            estimate.append(obs["hole_estimate"].astype(np.float64))
            truth.append(np.asarray(first_info(env)["true_hole_xy"], dtype=np.float64))
        out[sigma] = (np.stack(truth), np.stack(estimate))
    return out


def test_true_hole_within_10mm_of_nominal(reset_samples):
    truth, _ = reset_samples[2.0]
    offset = truth - np.array([0.50, 0.00])
    assert np.all(np.abs(offset) <= 0.010 + 1e-9)
    # Re-sampled every episode and actually spread over the range.
    assert np.ptp(offset[:, 0]) > 0.008 and np.ptp(offset[:, 1]) > 0.008


@pytest.mark.parametrize("sigma", [2.0, 4.0])
def test_estimate_noise_has_the_configured_sigma(reset_samples, sigma):
    truth, estimate = reset_samples[sigma]
    noise_mm = (estimate - truth).ravel() * 1000.0
    std = float(np.sqrt(np.mean(noise_mm**2)))
    # 60 samples: the sample std is within about +/- 35% of sigma with overwhelming probability.
    assert 0.65 * sigma < std < 1.35 * sigma, f"estimate noise std {std:.2f} mm, expected {sigma} mm"
    assert np.all(np.abs(noise_mm) < 6 * sigma)


def test_zero_sigma_estimate_equals_truth():
    env = make_env(seed=31, noise_sigma_mm=0.0)
    obs = env.reset()
    truth = np.asarray(first_info(env)["true_hole_xy"], dtype=np.float64)
    np.testing.assert_allclose(obs["hole_estimate"], truth, atol=1e-6)


def test_hole_estimate_is_constant_within_an_episode():
    env = make_env(seed=32)
    obs = env.reset()
    first = obs["hole_estimate"].copy()
    for _ in range(10):
        obs, *_ = env.step(zero_action())
        np.testing.assert_array_equal(obs["hole_estimate"], first)


# --------------------------------------------------------------------------- state semantics
def test_state_is_ee_site_position_in_base_frame_and_gripper_width():
    import mujoco

    env = make_env(seed=41)
    obs = env.reset()
    model, data = mj_handles(env)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    assert site_id >= 0, "docs/PROTOCOL.md §10.3: the scene must define a site named 'ee_site'"
    pos = data.site_xpos[site_id].copy()
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link0")
    if base_id >= 0:
        rot = data.xmat[base_id].reshape(3, 3)
        pos = rot.T @ (pos - data.xpos[base_id])
    np.testing.assert_allclose(obs["state"][:3], pos, atol=1e-5)
    assert 0.0 <= float(obs["state"][3]) <= 0.081, "gripper width outside the Panda's 0-80 mm range"


def test_start_pose_is_above_the_fixture_and_not_inserted():
    c = require("sim.constants")
    env = make_env(seed=42)
    obs = env.reset()
    info = first_info(env)
    peg_bottom_z = float(obs["state"][2]) - c.PEG_BOTTOM_BELOW_EE_M
    assert peg_bottom_z > c.HOLE_TOP_Z_M + 0.005, "the peg must start above the fixture"
    assert info["insertion_depth_m"] < 0.001
    assert not info["success"]


# --------------------------------------------------------------------------- rendering
def test_render_frame_returns_rgb_or_none():
    env = make_env(seed=51, render=True)
    env.reset()
    frame = env.render_frame()
    if frame is None:
        return  # no GL backend: allowed by the contract
    assert isinstance(frame, np.ndarray)
    assert frame.ndim == 3 and frame.shape[2] == 3
    assert frame.dtype == np.uint8
