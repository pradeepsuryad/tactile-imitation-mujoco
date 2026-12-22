"""Normalisation rule as amended (docs/PROTOCOL.md §10.10), on hand-built statistics.

Tested through the same call the dataset builder makes:
``normalisation.mask_inactive_stats(stats, normalisation.taxel_indices(obs_mode))``.

* the gripper width (``observation.state[3]``) is constant by design: masked, not an error, in both
  variants;
* an inactive end-effector position channel (``observation.state[0:3]``) or ``action`` channel stops
  the build with an error;
* taxels below 10% of the largest taxel standard deviation are masked; the 10% rule applies to the
  18 taxel channels only;
* a bounded input (1 N) on a masked channel normalises to below 1e-5 under mean/std and min/max.
"""
from __future__ import annotations

import copy

import numpy as np
import pytest

from tests.helpers import require

STATE, ENV_STATE, ACTION = "observation.state", "observation.environment_state", "action"
MASK = {"mean": 0.0, "std": 1e6, "min": -1e6, "max": 1e6}
MODES = ("touch", "notouch")

# Taxel standard deviations (N). Largest 2.0, so the 10% line is 0.2: 0.2004 stays active, 0.1996 is cut.
TAXEL_STD = [2.0, 0.5, 0.2004, 0.1996, 0.0, 5e-7, 0.0, 0.0, 0.0,
             1.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.3]
ACTIVE_TAXELS = [0, 1, 2, 9, 17]
# Wrist F/T: the last channel is constant (masked); 0.05 is far below the taxel 10% line but stays active.
WRIST_STD = [3.0, 1.2, 2.0, 0.05, 0.3, 0.0]
EXPECTED_MASKED_TOUCH = sorted([2 + i for i in range(18) if i not in ACTIVE_TAXELS] + [20 + 5])
GRIPPER_WIDTH_M = 0.02


def _norm():
    mod = require("data.normalisation")
    for name in ("mask_inactive_stats", "taxel_indices"):
        if not callable(getattr(mod, name, None)):
            pytest.skip(f"data/normalisation.py has no {name} yet (docs/PROTOCOL.md §10.10)")
    return mod


def _channel(mean: float, std: float) -> dict[str, float]:
    return {"mean": mean, "std": std, "min": mean - 3 * std, "max": mean + 3 * std}


def _feature(channels: list[dict[str, float]], count: int = 1000) -> dict[str, list]:
    out: dict[str, list] = {k: [c[k] for c in channels] for k in ("mean", "std", "min", "max")}
    out["count"] = [count]
    return out


def _stats(obs_mode: str, gripper_constant: bool = True) -> dict:
    """Statistics as the builder measures them; the gripper width is constant by default (as in the task)."""
    gripper = _channel(GRIPPER_WIDTH_M, 0.0) if gripper_constant else _channel(GRIPPER_WIDTH_M, 1e-4)
    env = [_channel(0.5, 0.006), _channel(0.0, 0.006)]
    if obs_mode == "touch":
        env += [_channel(0.1 * (i + 1), s) for i, s in enumerate(TAXEL_STD)]
        env += [_channel(0.2 * i, s) for i, s in enumerate(WRIST_STD)]
    return {
        STATE: _feature([_channel(0.5, 0.006), _channel(0.0, 0.007), _channel(0.15, 0.011), gripper]),
        ENV_STATE: _feature(env),
        ACTION: _feature([_channel(0.0, 0.001)] * 3),
    }


def _apply(stats: dict, obs_mode: str) -> tuple[dict, dict]:
    mod = _norm()
    out = mod.mask_inactive_stats(copy.deepcopy(stats), mod.taxel_indices(obs_mode))
    if isinstance(out, tuple):
        masked, report = out[0], (out[1] if len(out) > 1 else {})
    else:
        masked, report = out, {}
    assert isinstance(masked, dict) and ENV_STATE in masked, f"unexpected return value {type(out).__name__}"
    return masked, report


def _assert_masked(feature: dict, index: int, label: str) -> None:
    for name, value in MASK.items():
        got = float(feature[name][index])
        assert got == pytest.approx(value, rel=1e-12), f"{label}[{index}] {name} = {got}, expected {value}"


def _make_inactive(stats: dict, key: str, index: int) -> None:
    mean = stats[key]["mean"][index]
    stats[key]["std"][index] = 5e-7
    stats[key]["min"][index] = mean
    stats[key]["max"][index] = mean


# ----------------------------------------------------------------------------- gripper width (amended)
@pytest.mark.parametrize("obs_mode", MODES)
def test_constant_gripper_width_is_masked_not_an_error(obs_mode):
    before = _stats(obs_mode, gripper_constant=True)
    out, report = _apply(before, obs_mode)            # must not raise (docs/PROTOCOL.md §10.10, amended)
    _assert_masked(out[STATE], 3, STATE)
    for name in ("mean", "std", "min", "max"):          # ee x, y, z keep their measured statistics
        np.testing.assert_array_equal(np.asarray(out[STATE][name][:3], dtype=np.float64),
                                      np.asarray(before[STATE][name][:3]), err_msg=name)
    masked = report.get("masked_channels", {}) if isinstance(report, dict) else {}
    if STATE in masked:
        assert sorted(masked[STATE]) == [3], f"masked state channels {masked[STATE]}, expected [3]"


@pytest.mark.parametrize("obs_mode", MODES)
def test_gripper_width_is_masked_whatever_its_spread(obs_mode):
    """The amended rule masks the gripper width because it is constant by design ("gripper width is
    masked; only ee x, y, z and the action channels are protected"). A residual spread from finger
    compliance (here 1e-4 m) must not turn it back into a live input; ee x, y, z stay unchanged."""
    before = _stats(obs_mode, gripper_constant=False)
    out, report = _apply(before, obs_mode)
    _assert_masked(out[STATE], 3, STATE)
    for name in ("mean", "std", "min", "max"):
        np.testing.assert_array_equal(np.asarray(out[STATE][name][:3], dtype=np.float64),
                                      np.asarray(before[STATE][name][:3]), err_msg=name)
    # The reason is recorded (it goes into data/manifest.json), and it is not the threshold rule.
    reasons = report.get("masked_channel_reasons", {}).get(STATE, {})
    assert "3" in reasons, f"no recorded reason for masking the gripper width: {report.get('masked_channel_reasons')}"
    mod = _norm()
    if hasattr(mod, "ALWAYS_MASKED_REASON"):
        assert reasons["3"] == mod.ALWAYS_MASKED_REASON
    if hasattr(mod, "INACTIVE_REASON"):
        assert reasons["3"] != mod.INACTIVE_REASON, "a varying gripper width was masked by the threshold rule?"
    assert sorted(report["masked_channels"][STATE]) == [3]


# ----------------------------------------------------------------------------- protected channels
@pytest.mark.parametrize("obs_mode", MODES)
@pytest.mark.parametrize("key, index", [(STATE, 0), (STATE, 1), (STATE, 2), (ACTION, 0), (ACTION, 1), (ACTION, 2)])
def test_inactive_ee_position_or_action_channel_raises(obs_mode, key, index):
    stats = _stats(obs_mode, gripper_constant=False)
    _apply(stats, obs_mode)                               # accepted before the change below
    _make_inactive(stats, key, index)
    with pytest.raises((ValueError, RuntimeError)):
        _apply(stats, obs_mode)


# ----------------------------------------------------------------------------- 10% taxel cut
def test_taxel_ten_percent_cut():
    before = _stats("touch", gripper_constant=False)
    out, report = _apply(before, "touch")
    std = np.asarray(out[ENV_STATE]["std"], dtype=np.float64)
    masked = [i for i in range(26) if std[i] == pytest.approx(1e6)]
    assert masked == EXPECTED_MASKED_TOUCH, f"masked {masked}, expected {EXPECTED_MASKED_TOUCH}"
    for index in EXPECTED_MASKED_TOUCH:
        _assert_masked(out[ENV_STATE], index, ENV_STATE)
    active = [i for i in range(26) if i not in EXPECTED_MASKED_TOUCH]
    for name in ("mean", "std", "min", "max"):
        np.testing.assert_array_equal(np.asarray(out[ENV_STATE][name], dtype=np.float64)[active],
                                      np.asarray(before[ENV_STATE][name])[active], err_msg=name)
    if isinstance(report, dict) and "n_active_taxels" in report:
        assert report["n_active_taxels"] == len(ACTIVE_TAXELS)


def test_ten_percent_rule_applies_to_taxels_only():
    out, _ = _apply(_stats("touch", gripper_constant=False), "touch")
    std = np.asarray(out[ENV_STATE]["std"], dtype=np.float64)
    assert std[0] == pytest.approx(0.006) and std[1] == pytest.approx(0.006)   # hole estimate
    assert std[20 + 3] == pytest.approx(0.05)                                   # wrist torque x


def test_notouch_environment_state_is_unchanged():
    before = _stats("notouch", gripper_constant=False)
    out, _ = _apply(before, "notouch")
    for key in (ENV_STATE, ACTION):
        for name in ("mean", "std", "min", "max"):
            np.testing.assert_array_equal(np.asarray(out[key][name], dtype=np.float64),
                                          np.asarray(before[key][name]), err_msg=f"{key}.{name}")


# ----------------------------------------------------------------------------- bounded input
def _masked_entries(obs_mode: str) -> list[tuple[str, int, dict]]:
    out, _ = _apply(_stats(obs_mode, gripper_constant=True), obs_mode)
    found = []
    for key, entry in out.items():
        for j, s in enumerate(entry["std"]):
            if float(s) == pytest.approx(1e6):
                found.append((key, j, entry))
    return found


@pytest.mark.parametrize("obs_mode", MODES)
@pytest.mark.parametrize("reading", [1.0, -1.0])
def test_one_newton_on_a_masked_channel_normalises_below_1e_5(obs_mode, reading):
    """Both normalisation formulas (LeRobot MEAN_STD and MIN_MAX), float32 and float64."""
    entries = _masked_entries(obs_mode)
    assert entries, "the fixture must produce masked channels"
    for key, j, entry in entries:
        for dtype in (np.float64, np.float32):
            x = dtype(reading)
            mean, std = dtype(entry["mean"][j]), dtype(entry["std"][j])
            low, high = dtype(entry["min"][j]), dtype(entry["max"][j])
            mean_std = (x - mean) / (std + dtype(1e-8))
            min_max = (x - low) / (high - low + dtype(1e-8)) * dtype(2.0) - dtype(1.0)
            assert abs(float(mean_std)) < 1e-5, f"{key}[{j}] {dtype.__name__}: mean/std gives {mean_std}"
            assert abs(float(min_max)) < 1e-5, f"{key}[{j}] {dtype.__name__}: min/max gives {min_max}"


def test_module_reference_formulas_agree_on_masked_channels():
    mod = _norm()
    if not (callable(getattr(mod, "normalise_mean_std", None)) and callable(getattr(mod, "normalise_min_max", None))):
        pytest.skip("data/normalisation.py has no reference normalisation formulas")
    out, _ = _apply(_stats("touch", gripper_constant=False), "touch")
    entry = out[ENV_STATE]
    x = np.ones(26, dtype=np.float32)
    for formula in (mod.normalise_mean_std, mod.normalise_min_max):
        y = np.asarray(formula(x, entry), dtype=np.float64)
        assert np.all(np.abs(y[EXPECTED_MASKED_TOUCH]) < 1e-5), f"{formula.__name__}: {y[EXPECTED_MASKED_TOUCH]}"
