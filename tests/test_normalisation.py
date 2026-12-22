"""Normalisation-mask tests (docs/PROTOCOL.md §10.10).

The rule under test, on hand-built statistics:
* a channel is inactive when its std is below 1e-6, or, for the 18 taxel channels only, below
  10% of the largest taxel std;
* an inactive channel is masked: mean 0, std 1e6, min -1e6, max 1e6;
* active channels keep their statistics unchanged;
* an inactive `observation.state` or `action` channel is an error.
"""
from __future__ import annotations

import copy
import inspect

import numpy as np
import pytest

from tests.helpers import require

STATE, ENV_STATE, ACTION = "observation.state", "observation.environment_state", "action"
MASK = {"mean": 0.0, "std": 1e6, "min": -1e6, "max": 1e6}
TAXELS = slice(2, 20)   # environment_state (touch) = hole estimate (2) + taxels (18) + wrist F/T (6)
PREFERRED_NAMES = (
    "mask_inactive_channels", "apply_normalisation_mask", "mask_inactive_stats", "apply_inactive_mask",
    "mask_stats", "normalisation_mask",
)


def _mask_function():
    # The rule lives in data/normalisation.py; the builder calls it with the taxel indices of the
    # variant. Use that same call when it exists.
    try:
        norm = require("data.normalisation")
    except pytest.skip.Exception:
        norm = None
    if norm is not None and callable(getattr(norm, "mask_inactive_stats", None)) \
            and callable(getattr(norm, "taxel_indices", None)):
        def builder_call(stats, obs_mode):
            return norm.mask_inactive_stats(stats, norm.taxel_indices(obs_mode))
        return builder_call
    builder = require("data.build_datasets")
    names = [n for n in PREFERRED_NAMES if callable(getattr(builder, n, None))]
    names += sorted(
        n for n, f in vars(builder).items()
        if callable(f) and not n.startswith("_") and "mask" in n.lower() and n not in names
        and getattr(f, "__module__", None) == builder.__name__
    )
    if not names:
        pytest.skip("data/build_datasets.py has no normalisation-mask function yet (docs/PROTOCOL.md §10.10)")
    return getattr(builder, names[0])


def _apply(stats: dict, obs_mode: str) -> dict:
    """Call the mask function (stats in, stats out) and return the statistics it produced."""
    func = _mask_function()
    kwargs = {}
    for name in inspect.signature(func).parameters:
        if name in ("obs_mode", "mode", "variant"):
            kwargs[name] = obs_mode
    out = func(copy.deepcopy(stats), **kwargs)
    candidates = out if isinstance(out, tuple) else (out,)
    for item in candidates:
        if isinstance(item, dict) and ENV_STATE in item and "std" in item[ENV_STATE]:
            return item
    pytest.fail(f"{func.__name__} did not return a statistics dict (got {type(out).__name__})")


def _channel(mean: float, std: float) -> dict[str, float]:
    return {"mean": mean, "std": std, "min": mean - 3 * std, "max": mean + 3 * std}


def _feature(channels: list[dict[str, float]], count: int = 1000) -> dict[str, list]:
    out: dict[str, list] = {k: [c[k] for c in channels] for k in ("mean", "std", "min", "max")}
    out["count"] = [count]
    return out


# Taxel standard deviations (N). The largest is 2.0, so the 10% line is 0.2.
TAXEL_STD = [2.0, 0.5, 0.21, 0.19, 0.0, 5e-7, 0.0, 0.0, 0.0,
             1.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.3]
ACTIVE_TAXELS = [0, 1, 2, 9, 17]
# Wrist F/T: the last channel is constant (masked). 0.05 is far below 10% of the largest
# taxel std, but that rule is for taxels only, so it stays active.
WRIST_STD = [3.0, 1.2, 2.0, 0.05, 0.3, 0.0]


def _touch_stats() -> dict:
    env = [_channel(0.5, 0.006), _channel(0.0, 0.006)]
    env += [_channel(0.1 * (i + 1), s) for i, s in enumerate(TAXEL_STD)]
    env += [_channel(0.2 * i, s) for i, s in enumerate(WRIST_STD)]
    return {
        STATE: _feature([_channel(0.5, 0.006), _channel(0.0, 0.007), _channel(0.15, 0.011), _channel(0.02, 1e-4)]),
        ENV_STATE: _feature(env),
        ACTION: _feature([_channel(0.0, 0.001)] * 3),
    }


def _notouch_stats() -> dict:
    stats = _touch_stats()
    stats[ENV_STATE] = _feature([_channel(0.5, 0.006), _channel(0.0, 0.006)])
    return stats


EXPECTED_MASKED = sorted(
    [2 + i for i in range(18) if i not in ACTIVE_TAXELS] + [20 + 5]
)


def _assert_masked(feature: dict, index: int) -> None:
    for name, value in MASK.items():
        assert feature[name][index] == pytest.approx(value, rel=1e-12), f"channel {index} {name} = {feature[name][index]}"


def test_constant_and_weak_taxel_channels_are_masked():
    out = _apply(_touch_stats(), "touch")
    env = out[ENV_STATE]
    masked = [i for i in range(26) if float(env["std"][i]) == pytest.approx(1e6)]
    assert masked == EXPECTED_MASKED, f"masked channels {masked}, expected {EXPECTED_MASKED}"
    for index in EXPECTED_MASKED:
        _assert_masked(env, index)


def _check_state_and_action(out: dict, before: dict) -> None:
    """ee x, y, z and every action channel keep their statistics; the gripper width
    (state[3]) is masked by design (docs/PROTOCOL.md §10.10)."""
    for name in ("mean", "std", "min", "max"):
        np.testing.assert_array_equal(np.asarray(out[ACTION][name], dtype=np.float64), np.asarray(before[ACTION][name]))
        np.testing.assert_array_equal(np.asarray(out[STATE][name][:3], dtype=np.float64),
                                      np.asarray(before[STATE][name][:3]))
    _assert_masked(out[STATE], 3)


def test_active_channels_are_unchanged():
    before = _touch_stats()
    out = _apply(before, "touch")
    _check_state_and_action(out, before)
    active = [i for i in range(26) if i not in EXPECTED_MASKED]
    for name in ("mean", "std", "min", "max"):
        got = np.asarray(out[ENV_STATE][name], dtype=np.float64)[active]
        np.testing.assert_array_equal(got, np.asarray(before[ENV_STATE][name])[active], err_msg=name)


def test_taxel_rule_does_not_apply_to_other_channels():
    """Hole estimate (std 0.006) and wrist torque (std 0.05) are far below 10% of the largest
    taxel std (0.2) and must stay active; only the 1e-6 rule applies to them."""
    out = _apply(_touch_stats(), "touch")
    std = np.asarray(out[ENV_STATE]["std"], dtype=np.float64)
    assert std[0] == pytest.approx(0.006) and std[1] == pytest.approx(0.006)
    assert std[20 + 3] == pytest.approx(0.05)


def test_notouch_statistics_are_unchanged():
    before = _notouch_stats()
    out = _apply(before, "notouch")
    _check_state_and_action(out, before)
    for name in ("mean", "std", "min", "max"):
        np.testing.assert_array_equal(np.asarray(out[ENV_STATE][name], dtype=np.float64), np.asarray(before[ENV_STATE][name]))


def test_mask_function_does_not_modify_its_input():
    func = _mask_function()
    stats = _touch_stats()
    snapshot = copy.deepcopy(stats)
    kwargs = {n: "touch" for n in inspect.signature(func).parameters if n in ("obs_mode", "mode", "variant")}
    func(stats, **kwargs)
    assert stats == snapshot, "the mask function must be pure (statistics in, statistics out)"


@pytest.mark.parametrize("key, index", [(STATE, 0), (STATE, 2), (ACTION, 2)])
def test_inactive_state_or_action_channel_is_an_error(key, index):
    # The gripper width (state[3]) is masked, not an error (docs/PROTOCOL.md §10.10);
    # see tests/test_normalisation_amended.py.
    _apply(_touch_stats(), "touch")   # the same statistics are accepted before the change below
    for mode, builder in (("touch", _touch_stats), ("notouch", _notouch_stats)):
        stats = builder()
        mean = stats[key]["mean"][index]
        stats[key]["std"][index] = 5e-7
        stats[key]["min"][index] = mean
        stats[key]["max"][index] = mean
        with pytest.raises((ValueError, RuntimeError)):
            _apply(stats, mode)


@pytest.mark.parametrize("reading", [1.0, -1.0, 0.0])
def test_masked_channel_normalises_to_about_zero(reading):
    """1 N on a masked channel is below 1e-5 after normalisation, under the mean/std formula
    and under the min/max formula, in float64 and in float32."""
    out = _apply(_touch_stats(), "touch")[ENV_STATE]
    for dtype in (np.float64, np.float32):
        x = dtype(reading)
        for index in EXPECTED_MASKED:
            mean, std = dtype(out["mean"][index]), dtype(out["std"][index])
            low, high = dtype(out["min"][index]), dtype(out["max"][index])
            mean_std = (x - mean) / (std + dtype(1e-8))
            min_max = (x - low) / (high - low + dtype(1e-8)) * dtype(2.0) - dtype(1.0)
            assert abs(float(mean_std)) < 1e-5, f"channel {index} {dtype.__name__}: mean/std gives {mean_std}"
            assert abs(float(min_max)) < 1e-5, f"channel {index} {dtype.__name__}: min/max gives {min_max}"


def test_active_channel_is_not_squashed():
    """Control for the test above: an active taxel keeps a normal scale after normalisation."""
    out = _apply(_touch_stats(), "touch")[ENV_STATE]
    index = 2 + 0
    value = (out["mean"][index] + 1.0 - out["mean"][index]) / (out["std"][index] + 1e-8)
    assert value == pytest.approx(0.5, rel=1e-6)
