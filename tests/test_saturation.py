"""Sensor saturation (docs/PROTOCOL.md §10.16) and leakage under the clipped observation (§2).

* every observation stays within the limits in `sim/constants.py` during a short jittery rollout
  that pushes the peg into the fixture;
* `info["peak_wrist_force_n"]` comes from the unclipped signal: with the limits patched down to a
  few newtons the observation is clipped while the reported peak force exceeds the clip;
* the clipped observation still carries no copy of `info["true_hole_xy"]`.
Skips with a reason until the saturation constants exist.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.helpers import OBS_SPEC, find_leaking_columns, make_env, obs_vector, require

LIMIT_NAMES = ("TAXEL_RANGE_N", "WRIST_FORCE_RANGE_N", "WRIST_TORQUE_RANGE_NM")
CONTRACT_VALUES = {"TAXEL_RANGE_N": 70.0, "WRIST_FORCE_RANGE_N": 150.0, "WRIST_TORQUE_RANGE_NM": 15.0}
ACTION_LIMIT_M = 0.005


def _constants():
    const = require("sim.constants")
    missing = [n for n in LIMIT_NAMES if not hasattr(const, n)]
    if missing:
        pytest.skip(f"sensor saturation has not landed: sim/constants.py lacks {missing} (docs/PROTOCOL.md §10.16)")
    return const


def _limit(value) -> float:
    arr = np.abs(np.asarray(value, dtype=np.float64)).ravel()
    return float(arr.max())


def _limits(const) -> dict[str, float]:
    return {n: _limit(getattr(const, n)) for n in LIMIT_NAMES}


def _jitter_rollout(seed: int, n_steps: int = 40):
    """Descend into the fixture, then random full-limit actions with a downward bias."""
    env = make_env(seed, noise_sigma_mm=2.0)
    obs = env.reset()
    rng = np.random.default_rng(seed)
    observations, info = [obs], {}
    for t in range(n_steps):
        if t < 8:
            a = np.array([0.0, 0.0, -ACTION_LIMIT_M])
        else:
            a = rng.uniform(-ACTION_LIMIT_M, ACTION_LIMIT_M, 3)
            a[2] = rng.uniform(-ACTION_LIMIT_M, 0.2 * ACTION_LIMIT_M)
        obs, _, terminated, truncated, info = env.step(a.astype(np.float32))
        observations.append(obs)
        if terminated or truncated:
            break
    return observations, info


def _check_within(observations, limits: dict[str, float]) -> None:
    for t, obs in enumerate(observations):
        assert set(obs) == set(OBS_SPEC), f"step {t}: obs keys {sorted(obs)}"
        taxels = np.asarray(obs["touch_taxels"], dtype=np.float64)
        ft = np.asarray(obs["wrist_ft"], dtype=np.float64)
        assert np.all(np.isfinite(taxels)) and np.all(np.isfinite(ft)), f"step {t}: non-finite sensor value"
        tol = 1e-6
        assert np.all(np.abs(taxels) <= limits["TAXEL_RANGE_N"] * (1 + tol)), f"step {t}: taxel {taxels.max()} N"
        assert np.all(np.abs(ft[:3]) <= limits["WRIST_FORCE_RANGE_N"] * (1 + tol)), f"step {t}: force {ft[:3]}"
        assert np.all(np.abs(ft[3:]) <= limits["WRIST_TORQUE_RANGE_NM"] * (1 + tol)), f"step {t}: torque {ft[3:]}"


def test_saturation_constants_match_the_contract():
    limits = _limits(_constants())
    for name, value in CONTRACT_VALUES.items():
        assert limits[name] == pytest.approx(value), f"{name} = {limits[name]}, docs/PROTOCOL.md §10.16 says ±{value}"


@pytest.mark.parametrize("seed", [3, 11])
def test_observation_within_limits_in_a_jittery_rollout(seed):
    limits = _limits(_constants())
    observations, info = _jitter_rollout(seed)
    _check_within(observations, limits)
    # Per-axis clipping never increases the force magnitude, so the unclipped peak bounds the clipped one.
    clipped_peak = max(float(np.linalg.norm(np.asarray(o["wrist_ft"], dtype=np.float64)[:3])) for o in observations)
    assert float(info["peak_wrist_force_n"]) >= clipped_peak * (1 - 1e-5) - 1e-4


def test_info_peak_force_uses_the_unclipped_signal(monkeypatch):
    """With the limits patched to 2 N / 0.05 N·m / 0.5 N, a contact of tens of newtons is clipped in
    the observation but reported in full by `info`."""
    const = _constants()
    small = {"TAXEL_RANGE_N": 0.5, "WRIST_FORCE_RANGE_N": 2.0, "WRIST_TORQUE_RANGE_NM": 0.05}
    env_mod = require("sim.env")
    for name, value in small.items():
        monkeypatch.setattr(const, name, value)
        if hasattr(env_mod, name):                 # in case the module copied the constant at import
            monkeypatch.setattr(env_mod, name, value)
    if hasattr(env_mod, "_FT_RANGE"):              # sim/env.py builds the wrist range array at import
        monkeypatch.setattr(env_mod, "_FT_RANGE", np.array([small["WRIST_FORCE_RANGE_N"]] * 3
                                                           + [small["WRIST_TORQUE_RANGE_NM"]] * 3))
    env = make_env(5, noise_sigma_mm=2.0)
    obs = env.reset()
    observations, info = [obs], {}
    for _ in range(20):                            # blind descent onto the fixture top
        obs, _, terminated, truncated, info = env.step(np.array([0.0, 0.0, -ACTION_LIMIT_M], dtype=np.float32))
        observations.append(obs)
        if terminated or truncated:
            break
    _check_within(observations, small)
    clip_norm = small["WRIST_FORCE_RANGE_N"] * np.sqrt(3.0)
    assert float(info["peak_wrist_force_n"]) > clip_norm, (
        f"peak_wrist_force_n {info['peak_wrist_force_n']} is within the clipped range ({clip_norm:.2f} N): "
        "info must use the unclipped signal (docs/PROTOCOL.md §10.16)")
    if "peak_wrist_force_raw_n" in info:
        assert float(info["peak_wrist_force_raw_n"]) > clip_norm
    assert bool(info["force_violation"]) == (float(info["peak_wrist_force_n"]) > 60.0)


def test_clipped_observation_does_not_reproduce_true_hole_xy():
    _constants()
    seeds = list(range(40, 48))
    firsts, means, truth = [], [], []
    for seed in seeds:
        observations, info = _jitter_rollout(seed, n_steps=16)
        vectors = np.stack([obs_vector(o) for o in observations])
        firsts.append(vectors[0])
        means.append(vectors.mean(axis=0))
        truth.append(np.asarray(info["true_hole_xy"], dtype=np.float64))
    truth_arr = np.stack(truth)
    for label, columns in (("first frame", np.stack(firsts)), ("episode mean", np.stack(means))):
        leaks = find_leaking_columns(columns, truth_arr, tol=1e-6)
        assert not leaks, f"clipped obs reproduces true_hole_xy ({label}): {leaks}"
