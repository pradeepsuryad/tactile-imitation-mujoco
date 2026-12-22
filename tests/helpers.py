"""Shared helpers for the test suite.

The suite is written against docs/PROTOCOL.md. A test whose module is not present yet
skips with a reason instead of erroring; a module that is present but broken fails.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_PACKAGES = ("sim", "control", "expert", "data", "policies", "eval", "analysis")
MENAGERIE_PANDA = REPO_ROOT / "third_party" / "mujoco_menagerie" / "franka_emika_panda"

OBS_SPEC: dict[str, tuple[int, ...]] = {
    "state": (4,),
    "hole_estimate": (2,),
    "touch_taxels": (18,),
    "wrist_ft": (6,),
}
INFO_KEYS = (
    "success",
    "insertion_depth_m",
    "peak_wrist_force_n",
    "force_violation",
    "contact_made",
    "true_hole_xy",
)
ACTION_LIMIT_M = 0.005
QA_SCRATCH = REPO_ROOT / "runs" / "_scratch" / "tests"


# --------------------------------------------------------------------------- imports
def require(module_name: str):
    """Import a project module, or skip the test if that module has not landed yet."""
    try:
        spec = importlib.util.find_spec(module_name)
    except ModuleNotFoundError:
        spec = None
    if spec is None:
        pytest.skip(f"{module_name} has not landed yet")
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if missing.split(".")[0] in PROJECT_PACKAGES:
            pytest.skip(f"{module_name} imports {missing}, which has not landed yet")
        raise


def require_attr(module, names: Iterable[str]):
    """Return the first attribute of ``module`` found among ``names`` or skip."""
    names = list(names)
    for name in names:
        if hasattr(module, name):
            return getattr(module, name)
    pytest.skip(f"{module.__name__} has none of {names} yet")


def require_menagerie() -> Path:
    if not (MENAGERIE_PANDA / "panda.xml").exists():
        pytest.skip("third_party/mujoco_menagerie/franka_emika_panda is not present")
    return MENAGERIE_PANDA


# --------------------------------------------------------------------------- environment
def make_env(seed: int, **kwargs):
    require_menagerie()
    env_mod = require("sim.env")
    cls = require_attr(env_mod, ["TactileInsertionEnv"])
    return cls(seed=seed, **kwargs)


def mj_handles(env) -> tuple[Any, Any]:
    """Find the MjModel / MjData held by an env (attribute names are not part of the contract)."""
    import mujoco

    model = data = None
    for name in ("model", "data", "_model", "_data", "mj_model", "mj_data"):
        value = getattr(env, name, None)
        if isinstance(value, mujoco.MjModel):
            model = value
        elif isinstance(value, mujoco.MjData):
            data = value
    if model is None or data is None:
        for value in vars(env).values():
            if model is None and isinstance(value, mujoco.MjModel):
                model = value
            if data is None and isinstance(value, mujoco.MjData):
                data = value
    if model is None or data is None:
        pytest.skip("the env does not expose its MjModel/MjData as attributes")
    return model, data


def zero_action() -> np.ndarray:
    return np.zeros(3, dtype=np.float32)


def first_info(env) -> dict:
    """info is only returned by step(); take one zero-action step to read it."""
    _, _, _, _, info = env.step(zero_action())
    return info


def obs_vector(obs: dict) -> np.ndarray:
    return np.concatenate([np.asarray(obs[k], dtype=np.float64).ravel() for k in OBS_SPEC])


def wrist_force(obs: dict) -> float:
    return float(np.linalg.norm(np.asarray(obs["wrist_ft"], dtype=np.float64)[:3]))


def run_expert_episode(seed: int, sigma_mm: float = 2.0, max_steps: int = 300) -> dict:
    """Roll the scripted expert (noise off) on the real env; returns the final info plus steps."""
    expert_mod = require("expert.scripted")
    expert_cls = require_attr(expert_mod, ["ScriptedInsertionExpert"])
    env = make_env(seed, noise_sigma_mm=sigma_mm, max_steps=max_steps)
    expert = expert_cls(seed=seed)
    obs = env.reset()
    expert.reset()
    info: dict = {}
    steps = 0
    actions = []
    observations = [obs]
    for _ in range(max_steps):
        action = np.asarray(expert.act(obs))
        actions.append(action.copy())
        obs, _, terminated, truncated, info = env.step(action)
        observations.append(obs)
        steps += 1
        if terminated or truncated:
            break
    return {"info": info, "steps": steps, "actions": actions, "observations": observations}


# --------------------------------------------------------------------------- leakage detector
def find_leaking_columns(
    columns: np.ndarray, truth: np.ndarray, tol: float = 1e-6, max_match_fraction: float = 0.05
) -> list[tuple[int, int, str]]:
    """Flag columns that reproduce the true hole position across episodes.

    columns: (n_episodes, n_columns), one value per episode (first frame or episode mean).
    truth:   (n_episodes, 2), true hole xy for the same episodes.

    A column leaks if it equals a truth axis (within ``tol``) in more than
    ``max_match_fraction`` of the episodes, or if it is the truth plus a constant offset
    (the difference has a spread below ``tol`` while the truth itself varies).
    Returns (column index, truth axis, reason) tuples.
    """
    columns = np.asarray(columns, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    assert columns.ndim == 2 and truth.shape == (columns.shape[0], 2)
    found: list[tuple[int, int, str]] = []
    for axis in range(2):
        t = truth[:, axis]
        truth_varies = np.ptp(t) > 100 * tol
        for j in range(columns.shape[1]):
            diff = columns[:, j] - t
            match_fraction = float(np.mean(np.abs(diff) < tol))
            if match_fraction > max_match_fraction:
                found.append((j, axis, f"equal to truth in {match_fraction:.0%} of episodes"))
            elif truth_varies and float(np.ptp(diff)) < tol:
                found.append((j, axis, "truth plus a constant offset"))
    return found


# --------------------------------------------------------------------------- datasets
def read_lerobot_frames(root: Path) -> dict[str, np.ndarray]:
    """Read every frame of a LeRobot dataset straight from its parquet files.

    Independent of the LeRobot Python API, so the check does not share code with the builder.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files under {root / 'data'}")
    table = pa.concat_tables([pq.read_table(f) for f in files], promote_options="default")
    out: dict[str, np.ndarray] = {}
    for name in table.column_names:
        values = table[name].to_pylist()
        try:
            out[name] = np.asarray(values)
        except ValueError:
            continue
    if "index" in out:
        order = np.argsort(out["index"], kind="stable")
        out = {k: v[order] for k, v in out.items()}
    return out


def lerobot_info(root: Path) -> dict:
    return json.loads((root / "meta" / "info.json").read_text())


def episode_lengths(frames: dict[str, np.ndarray]) -> dict[int, int]:
    ids, counts = np.unique(frames["episode_index"], return_counts=True)
    return {int(i): int(c) for i, c in zip(ids, counts)}


def first_frame_per_episode(frames: dict[str, np.ndarray], key: str) -> np.ndarray:
    ep = frames["episode_index"]
    return np.stack([frames[key][np.flatnonzero(ep == e)[0]] for e in np.unique(ep)])


def mean_per_episode(frames: dict[str, np.ndarray], key: str) -> np.ndarray:
    ep = frames["episode_index"]
    return np.stack([frames[key][ep == e].mean(axis=0) for e in np.unique(ep)])


# --------------------------------------------------------------------------- checkpoints
def find_checkpoints() -> list[tuple[str, str, Path]]:
    """(policy type, obs mode, run dir) for one trained run per combination, real or scratch."""
    found: dict[tuple[str, str], Path] = {}
    for config in sorted((REPO_ROOT / "runs").glob("**/checkpoints/last/pretrained_model/config.json")):
        if not (config.parent / "model.safetensors").exists():
            continue
        try:
            cfg = json.loads(config.read_text())
            dim = cfg["input_features"]["observation.environment_state"]["shape"][0]
        except (KeyError, ValueError, TypeError):
            continue
        mode = {26: "touch", 2: "notouch"}.get(dim)
        if mode:
            found.setdefault((str(cfg.get("type")), mode), config.parents[3])
    return [(policy, mode, path) for (policy, mode), path in sorted(found.items())]


def fake_obs(rng: np.random.Generator) -> dict:
    """A plausible observation with the contract's keys, shapes and dtypes (no simulator)."""
    return {
        "state": np.array([0.5, 0.0, 0.18, 0.02], dtype=np.float32) + rng.normal(0, 0.003, 4).astype(np.float32),
        "hole_estimate": np.array([0.5, 0.0], dtype=np.float32) + rng.normal(0, 0.005, 2).astype(np.float32),
        "touch_taxels": np.abs(rng.normal(0, 0.5, 18)).astype(np.float32),
        "wrist_ft": rng.normal(0, 2.0, 6).astype(np.float32),
    }


# --------------------------------------------------------------------------- reference statistics
def wilson_reference(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval without continuity correction (closed form)."""
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def mcnemar_exact_reference(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    from math import comb

    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2.0**n
    return float(min(1.0, 2.0 * tail))
