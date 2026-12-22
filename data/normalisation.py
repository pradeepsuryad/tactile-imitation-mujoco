"""Normalisation statistics rule (docs/PROTOCOL.md §10.10). Pure numpy; no dataset library needed.

Statistics are measured on the training-split frames. A channel that is (nearly) constant there
would be divided by a (nearly) zero spread at training and test time, so such channels are
masked: their statistics are replaced by values that map any reading to about 0 under mean/std,
min/max and quantile normalisation alike. Active channels keep their measured statistics.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from data import schema

INACTIVE_STD = 1e-6          # SI units
TAXEL_RELATIVE_STD = 0.10    # of the largest taxel standard deviation
MASK_SCALE = 1e6
MASK_VALUES: dict[str, float] = {
    "mean": 0.0, "std": MASK_SCALE, "min": -MASK_SCALE, "max": MASK_SCALE,
    "q01": -MASK_SCALE, "q10": -MASK_SCALE, "q50": 0.0, "q90": MASK_SCALE, "q99": MASK_SCALE,
}
QUANTILES: dict[str, float] = {"q01": 0.01, "q10": 0.10, "q50": 0.50, "q90": 0.90, "q99": 0.99}
# Channels whose inactivity stops the build (docs/PROTOCOL.md §10.10, last bullet): the end-effector
# position (observation.state[0:3]) and every action channel. The gripper width
# (observation.state[3]) is constant by design (the gripper stays closed), so it is not protected
# and is masked like any other inactive channel.
PROTECTED_CHANNELS: dict[str, tuple[int, ...]] = {
    schema.STATE_KEY: (0, 1, 2),
    schema.ACTION_KEY: tuple(range(len(schema.ACTION_NAMES))),
}
# Channels masked whatever their measured spread (docs/PROTOCOL.md §10.10 as amended): the gripper
# width is constant by design, because the gripper stays closed (§2). Its residual spread is
# finger compliance (micrometres), which the threshold rule alone would keep as a live input.
ALWAYS_MASKED: dict[str, tuple[int, ...]] = {schema.STATE_KEY: (3,)}
ALWAYS_MASKED_REASON = "constant by design, docs/PROTOCOL.md §10.10"
INACTIVE_REASON = "inactive by the standard-deviation rule, docs/PROTOCOL.md §10.10"
N_TAXELS = len(schema.TAXEL_NAMES)
INACTIVE_RULE = (
    f"standard deviation over the training-split frames below {INACTIVE_STD:g} (SI units), or, for the "
    f"{N_TAXELS} taxel channels, below {TAXEL_RELATIVE_STD:g} x the largest taxel standard deviation; "
    f"observation.state[3] (gripper width) is always masked ({ALWAYS_MASKED_REASON}); "
    f"masked statistics are mean 0, std {MASK_SCALE:g}, min -{MASK_SCALE:g}, max {MASK_SCALE:g}, "
    f"quantiles q01/q10 -{MASK_SCALE:g}, q50 0, q90/q99 {MASK_SCALE:g}"
)


def masked_set(key: str, std: Sequence[float], taxels: Sequence[int] = ()) -> list[int]:
    """Channels of ``key`` to mask: the inactive ones plus the always-masked ones."""
    dim = len(np.asarray(std).reshape(-1))
    always = {j for j in ALWAYS_MASKED.get(key, ()) if j < dim}
    return sorted(set(inactive_channels(std, taxels)) | always)


def taxel_indices(obs_mode: str) -> dict[str, list[int]]:
    """Channel indices of the taxels inside each feature (touch: environment_state[2:20])."""
    if obs_mode == "touch":
        start = len(schema.HOLE_NAMES)
        return {schema.ENV_STATE_KEY: list(range(start, start + N_TAXELS))}
    return {}


def measure_stats(columns: Mapping[str, np.ndarray], keys: Sequence[str] = schema.FEATURE_KEYS) -> dict:
    """Per-channel statistics of ``columns[key]`` (frames x channels), as plain lists."""
    stats: dict[str, dict[str, list]] = {}
    for key in keys:
        arr = np.asarray(columns[key], dtype=np.float64)
        entry = {
            "mean": arr.mean(axis=0), "std": arr.std(axis=0), "min": arr.min(axis=0), "max": arr.max(axis=0),
            **{name: np.quantile(arr, q, axis=0) for name, q in QUANTILES.items()},
        }
        stats[key] = {name: value.tolist() for name, value in entry.items()}
        stats[key]["count"] = [int(arr.shape[0])]
    return stats


def inactive_channels(std: Sequence[float], taxels: Sequence[int] = ()) -> list[int]:
    """Indices of inactive channels given per-channel standard deviations."""
    std_arr = np.asarray(std, dtype=np.float64).reshape(-1)
    inactive = std_arr < INACTIVE_STD
    taxels = list(taxels)
    if taxels:
        limit = TAXEL_RELATIVE_STD * float(std_arr[taxels].max())
        for j in taxels:
            if std_arr[j] < limit:
                inactive[j] = True
    return [int(j) for j in np.flatnonzero(inactive)]


def mask_inactive_stats(
    stats: Mapping[str, Mapping[str, Sequence[float]]],
    taxels: Mapping[str, Sequence[int]] | None = None,
    protected: Mapping[str, Sequence[int]] | None = None,
) -> tuple[dict, dict]:
    """Return (masked statistics, report). The input is not modified.

    Raises ``ValueError`` if a protected channel (``PROTECTED_CHANNELS`` by default) is inactive.
    """
    taxels = dict(taxels or {})
    protected = PROTECTED_CHANNELS if protected is None else protected
    out: dict[str, dict] = {}
    masked_channels: dict[str, list[int]] = {}
    reasons: dict[str, dict[str, str]] = {}
    for key, entry in stats.items():
        new_entry = {name: (list(value) if isinstance(value, (list, tuple, np.ndarray)) else value)
                     for name, value in entry.items()}
        by_rule = inactive_channels(entry["std"], taxels.get(key, ()))
        hard = sorted(set(by_rule) & set(protected.get(key, ())))
        if hard:
            raise ValueError(
                f"{key} has inactive protected channel(s) {hard} (std {[float(entry['std'][j]) for j in hard]}); "
                "the build stops (docs/PROTOCOL.md §10.10)"
            )
        flagged = masked_set(key, entry["std"], taxels.get(key, ()))
        reasons[key] = {str(j): (ALWAYS_MASKED_REASON if j in ALWAYS_MASKED.get(key, ()) else INACTIVE_REASON)
                        for j in flagged}
        for name, value in MASK_VALUES.items():
            if name in new_entry:
                column = [float(v) for v in new_entry[name]]
                for j in flagged:
                    column[j] = value
                new_entry[name] = column
        out[key] = new_entry
        masked_channels[key] = flagged
    n_taxels = sum(len(v) for v in taxels.values())
    n_masked_taxels = sum(len(set(taxels.get(k, ())) & set(v)) for k, v in masked_channels.items())
    ratios: dict[str, float | None] = {}
    for key, indices in taxels.items():
        std = np.asarray(stats[key]["std"], dtype=np.float64)
        largest = float(std[list(indices)].max())
        for j in indices:
            name = schema.ENV_STATE_NAMES["touch"][j] if key == schema.ENV_STATE_KEY else f"{key}[{j}]"
            ratios[name] = float(std[j] / largest) if largest > 0 else None
    report = {
        "masked_channels": masked_channels,
        "masked_channel_reasons": reasons,
        "always_masked": {k: list(v) for k, v in ALWAYS_MASKED.items()},
        "n_taxels": n_taxels,
        "n_active_taxels": n_taxels - n_masked_taxels,
        "taxel_std_over_largest": ratios,
    }
    return out, report


def normalise_mean_std(x: np.ndarray, entry: Mapping[str, Sequence[float]], eps: float = 1e-8) -> np.ndarray:
    """Reference formula of LeRobot's MEAN_STD mode, in float32."""
    x = np.asarray(x, dtype=np.float32)
    return (x - np.asarray(entry["mean"], np.float32)) / (np.asarray(entry["std"], np.float32) + np.float32(eps))


def normalise_min_max(x: np.ndarray, entry: Mapping[str, Sequence[float]], eps: float = 1e-8) -> np.ndarray:
    """Reference formula of LeRobot's MIN_MAX mode (to [-1, 1]), in float32."""
    x = np.asarray(x, dtype=np.float32)
    lo, hi = np.asarray(entry["min"], np.float32), np.asarray(entry["max"], np.float32)
    denom = hi - lo
    denom = np.where(denom == 0, np.float32(eps), denom)
    return np.float32(2) * (x - lo) / denom - np.float32(1)
