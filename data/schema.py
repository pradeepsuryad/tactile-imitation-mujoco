"""Dataset schema shared by the dataset builder, the synthetic-data tool and the loaders.

Defined by docs/PROTOCOL.md §5: two datasets built from the same expert episodes, differing only in
``observation.environment_state``.
"""
from __future__ import annotations

import numpy as np

FPS: int = 20  # docs/PROTOCOL.md §5 (equals the 20 Hz control rate of §1)
TASK: str = "insert the peg into the hole"
OBS_MODES: tuple[str, str] = ("touch", "notouch")

STATE_KEY = "observation.state"
ENV_STATE_KEY = "observation.environment_state"
ACTION_KEY = "action"
FEATURE_KEYS: tuple[str, str, str] = (STATE_KEY, ENV_STATE_KEY, ACTION_KEY)

# Raw episode arrays (docs/PROTOCOL.md §4, with the two action arrays of §10.25) and their per-frame
# widths. Only these arrays are ever read from a raw episode file; anything else in the file (for
# example a true hole position) is ignored by construction.
#   action_clean    - the expert's intended action (clipped, float32): the dataset ``action`` label.
#   action_executed - the action sent to the simulator (clean + data-collection noise, clipped,
#                     float32): used only to replay the episode (``--audit_env``), never as a label.
# A raw file from before §10.25 holds a single ``action`` array (the executed one); it is rejected,
# so a noisy executed action can never become a training label by accident.
RAW_CLEAN_ACTION_KEY = "action_clean"
RAW_EXECUTED_ACTION_KEY = "action_executed"
RAW_ACTION_KEYS: tuple[str, str] = (RAW_CLEAN_ACTION_KEY, RAW_EXECUTED_ACTION_KEY)
RAW_ARRAY_DIMS: dict[str, int] = {
    "state": 4,
    "hole_estimate": 2,
    "touch_taxels": 18,
    "wrist_ft": 6,
    RAW_CLEAN_ACTION_KEY: 3,
    RAW_EXECUTED_ACTION_KEY: 3,
}
LEGACY_RAW_ACTION_KEY = "action"
# Recorded in the data manifest: which raw action array the dataset ``action`` is copied from.
ACTION_LABEL = "clean"
RAW_SCALARS: tuple[str, ...] = ("success", "seed", "sigma_mm", "steps")

STATE_NAMES = ["ee_x", "ee_y", "ee_z", "gripper_width"]
ACTION_NAMES = ["dx", "dy", "dz"]
HOLE_NAMES = ["hole_est_x", "hole_est_y"]
TAXEL_NAMES = [f"taxel_{side}_{r}{c}" for side in ("left", "right") for r in range(3) for c in range(3)]
WRIST_NAMES = ["wrist_fx", "wrist_fy", "wrist_fz", "wrist_tx", "wrist_ty", "wrist_tz"]

ENV_STATE_NAMES: dict[str, list[str]] = {
    "touch": HOLE_NAMES + TAXEL_NAMES + WRIST_NAMES,
    "notouch": list(HOLE_NAMES),
}
ENV_STATE_DIM: dict[str, int] = {mode: len(names) for mode, names in ENV_STATE_NAMES.items()}  # 26 / 2


def feature_spec(obs_mode: str) -> dict[str, dict]:
    """Feature dictionary in the form the LeRobot dataset writer expects."""
    _check_mode(obs_mode)
    return {
        STATE_KEY: {"dtype": "float32", "shape": (len(STATE_NAMES),), "names": list(STATE_NAMES)},
        ENV_STATE_KEY: {
            "dtype": "float32",
            "shape": (ENV_STATE_DIM[obs_mode],),
            "names": list(ENV_STATE_NAMES[obs_mode]),
        },
        ACTION_KEY: {"dtype": "float32", "shape": (len(ACTION_NAMES),), "names": list(ACTION_NAMES)},
    }


def feature_shapes(obs_mode: str) -> dict[str, list[int]]:
    return {key: list(spec["shape"]) for key, spec in feature_spec(obs_mode).items()}


def environment_state(
    hole_estimate: np.ndarray, touch_taxels: np.ndarray, wrist_ft: np.ndarray, obs_mode: str
) -> np.ndarray:
    """Build ``observation.environment_state`` for one frame (1-D) or a whole episode (2-D).

    touch   -> concat(hole_estimate, touch_taxels, wrist_ft), 26 values
    notouch -> hole_estimate, 2 values
    """
    _check_mode(obs_mode)
    if obs_mode == "touch":
        out = np.concatenate([hole_estimate, touch_taxels, wrist_ft], axis=-1)
    else:
        out = np.asarray(hole_estimate)
    return np.ascontiguousarray(out, dtype=np.float32)


def episode_features(raw: dict[str, np.ndarray], obs_mode: str) -> dict[str, np.ndarray]:
    """Map validated raw episode arrays to the three dataset features, each (T, dim) float32."""
    return {
        STATE_KEY: np.ascontiguousarray(raw["state"], dtype=np.float32),
        ENV_STATE_KEY: environment_state(raw["hole_estimate"], raw["touch_taxels"], raw["wrist_ft"], obs_mode),
        ACTION_KEY: np.ascontiguousarray(raw[RAW_CLEAN_ACTION_KEY], dtype=np.float32),  # §10.25: clean label
    }


def _check_mode(obs_mode: str) -> None:
    if obs_mode not in OBS_MODES:
        raise ValueError(f"obs_mode must be one of {OBS_MODES}, got {obs_mode!r}")
