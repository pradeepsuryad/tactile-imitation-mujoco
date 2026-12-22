"""Data-leakage tests (docs/PROTOCOL.md §2, the `true_hole_xy` warning; §4, §5, §7).

`info["true_hole_xy"]` is for evaluation and tests only. These tests check that it does not
reach (a) the observation, (b) the scripted expert, (c) any dataset column, or (d) the
policy inputs built by `PolicyRunner`.
"""
from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from tests.helpers import (
    OBS_SPEC,
    REPO_ROOT,
    find_checkpoints,
    find_leaking_columns,
    first_frame_per_episode,
    first_info,
    make_env,
    mean_per_episode,
    obs_vector,
    read_lerobot_frames,
    require,
    require_attr,
    zero_action,
)

FORBIDDEN = "true_hole"
FEATURE_KEYS = ("observation.state", "observation.environment_state", "action")


# --------------------------------------------------------------------------- helpers
def _docstring_nodes(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                ids.add(id(body[0].value))
    return ids


def _forbidden_uses(path: Path, needle: str = FORBIDDEN) -> list[str]:
    """Every use of `needle` in code (names, attributes, string constants, keywords, arguments).
    Docstrings and comments are prose and are ignored."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    docstrings = _docstring_nodes(tree)
    hits: list[str] = []
    for node in ast.walk(tree):
        text = None
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            text = node.value
        elif isinstance(node, ast.Name):
            text = node.id
        elif isinstance(node, ast.Attribute):
            text = node.attr
        elif isinstance(node, ast.arg):
            text = node.arg
        elif isinstance(node, ast.keyword):
            text = node.arg or ""
        if text and needle in text:
            hits.append(f"{path.relative_to(REPO_ROOT).as_posix()}:{getattr(node, 'lineno', '?')}: {text!r}")
    return hits


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def _package_sources(package: str) -> list[Path]:
    files = sorted(p for p in (REPO_ROOT / package).rglob("*.py") if p.stat().st_size > 0)
    if not files:
        pytest.skip(f"{package}/ has no source files yet")
    return files


class GuardedObs(dict):
    """An observation dict that records which keys are read."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.read: set[str] = set()

    def __getitem__(self, key):
        self.read.add(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.read.add(key)
        return super().get(key, default)

    def items(self):
        self.read.update(self.keys())
        return super().items()

    def values(self):
        self.read.update(self.keys())
        return super().values()


def _fake_obs(rng: np.random.Generator) -> dict:
    return {
        "state": np.array([0.5, 0.0, 0.18, 0.02], dtype=np.float32) + rng.normal(0, 0.003, 4).astype(np.float32),
        "hole_estimate": np.array([0.5, 0.0], dtype=np.float32) + rng.normal(0, 0.005, 2).astype(np.float32),
        "touch_taxels": np.abs(rng.normal(0, 0.5, 18)).astype(np.float32),
        "wrist_ft": rng.normal(0, 2.0, 6).astype(np.float32),
    }


# --------------------------------------------------------------------------- detector self-test
def test_leak_detector_catches_planted_leaks():
    rng = np.random.default_rng(0)
    truth = np.array([0.5, 0.0]) + rng.uniform(-0.01, 0.01, size=(40, 2))
    clean = np.column_stack([
        truth[:, 0] + rng.normal(0, 0.002, 40),     # a noisy estimate is not a leak
        truth[:, 1] + rng.normal(0, 0.002, 40),
        np.full(40, 0.18),                          # a constant column
        rng.normal(0, 1.0, 40),
    ])
    assert find_leaking_columns(clean, truth) == []
    copy = clean.copy()
    copy[:, 3] = truth[:, 1].astype(np.float32)     # float32 copy of the true y
    assert [(j, axis) for j, axis, _ in find_leaking_columns(copy, truth)] == [(3, 1)]
    shifted = clean.copy()
    shifted[:, 2] = truth[:, 0] - 0.5               # truth with a constant offset
    assert [(j, axis) for j, axis, _ in find_leaking_columns(shifted, truth)] == [(2, 0)]
    partial = clean.copy()
    partial[:10, 0] = truth[:10, 0]                 # leaked in a quarter of the episodes
    assert [(j, axis) for j, axis, _ in find_leaking_columns(partial, truth)] == [(0, 0)]


# --------------------------------------------------------------------------- (a) observations
def test_obs_has_only_the_four_contract_keys():
    env = make_env(seed=0)
    obs = env.reset()
    assert set(obs) == set(OBS_SPEC)
    obs, _, _, _, info = env.step(zero_action())
    assert set(obs) == set(OBS_SPEC)
    assert "true_hole_xy" in info, "info must carry true_hole_xy for evaluation (docs/PROTOCOL.md §2)"
    assert not any(FORBIDDEN in key for key in obs)


def test_true_hole_xy_is_not_in_any_obs_channel():
    env = make_env(seed=0)
    truth, at_reset, after_steps = [], [], []
    for i in range(24):
        obs = env.reset(seed=7000 + i)
        at_reset.append(obs_vector(obs))
        info = first_info(env)
        for _ in range(4):
            obs, _, _, _, info = env.step(zero_action())
        after_steps.append(obs_vector(obs))
        truth.append(np.asarray(info["true_hole_xy"], dtype=np.float64))
    truth = np.stack(truth)
    assert np.ptp(truth[:, 0]) > 0.005, "the true hole position did not vary across resets"
    for name, rows in (("reset", at_reset), ("step 5", after_steps)):
        leaks = find_leaking_columns(np.stack(rows), truth)
        assert not leaks, f"obs channel reproduces true_hole_xy at {name}: {leaks}"


def test_shared_constants_do_not_hold_the_true_hole_position():
    constants = require("sim.constants")
    names = [n for n in dir(constants) if not n.startswith("_")]
    assert not [n for n in names if "TRUE" in n.upper()], "the true hole xy must never be a constant"


# --------------------------------------------------------------------------- (b) expert
def test_expert_source_never_reads_true_hole_xy():
    hits = [hit for path in _package_sources("expert") for hit in _forbidden_uses(path)]
    assert not hits, "expert/ refers to the true hole position:\n" + "\n".join(hits)


def test_expert_policy_module_is_observation_only():
    path = REPO_ROOT / "expert" / "scripted.py"
    if not path.exists():
        pytest.skip("expert/scripted.py has not landed yet")
    imports = _imports(path)
    assert not {m for m in imports if m == "mujoco" or m.startswith("sim.env") or m.startswith("sim.scene")}, (
        f"expert/scripted.py imports simulator internals: {sorted(imports)}"
    )
    tree = ast.parse(path.read_text(encoding="utf-8"))
    info_names = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "info"]
    assert not info_names, f"expert/scripted.py uses a variable named 'info' at lines {info_names}"


def test_expert_reads_only_obs_keys_and_takes_no_env():
    scripted = require("expert.scripted")
    expert_cls = require_attr(scripted, ["ScriptedInsertionExpert"])
    act_params = list(inspect.signature(expert_cls.act).parameters)
    assert act_params == ["self", "obs"], f"act signature is {act_params}, expected (self, obs)"
    init_params = set(inspect.signature(expert_cls.__init__).parameters) - {"self"}
    assert {"seed", "action_noise_mm"} <= init_params
    assert not {p for p in init_params if "env" in p or "hole" in p or "info" in p}

    env = make_env(seed=0)
    expert = expert_cls(seed=0)
    obs = env.reset(seed=7100)
    expert.reset()
    read: set[str] = set()
    for _ in range(120):
        guarded = GuardedObs(obs)
        action = expert.act(guarded)
        read |= guarded.read
        obs, _, terminated, truncated, _ = env.step(np.asarray(action, dtype=np.float32))
        if terminated or truncated:
            break
    assert read <= set(OBS_SPEC), f"the expert read keys outside the observation: {read - set(OBS_SPEC)}"
    assert {"state", "hole_estimate"} <= read


def test_expert_actions_are_a_function_of_the_observation_history_only():
    """Replay the recorded observations into a fresh expert, with no simulator: same actions."""
    scripted = require("expert.scripted")
    expert_cls = require_attr(scripted, ["ScriptedInsertionExpert"])
    env = make_env(seed=0)
    expert = expert_cls(seed=3)
    obs = env.reset(seed=7200)
    expert.reset()
    observations, actions = [], []
    for _ in range(150):
        observations.append({k: v.copy() for k, v in obs.items()})
        action = np.asarray(expert.act(obs), dtype=np.float32)
        actions.append(action.copy())
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    replay = expert_cls(seed=3)
    replay.reset()
    for i, (o, a) in enumerate(zip(observations, actions)):
        np.testing.assert_array_equal(np.asarray(replay.act(o), dtype=np.float32), a, err_msg=f"step {i}")


# --------------------------------------------------------------------------- (c) datasets
RAW_DIR = REPO_ROOT / "data" / "raw"
RAW_ARRAYS = ("state", "hole_estimate", "touch_taxels", "wrist_ft", "action_clean", "action_executed")  # §10.25


def _truth_for_seeds(seeds: list[int], sigma_mm: float, expected_estimates: np.ndarray) -> np.ndarray:
    """Re-create each episode's scene from its seed and read the true hole xy from `info`.

    The first hole estimate of the re-created scene must equal the stored one; otherwise the
    stored episode cannot be tied to a true hole position and the check cannot be trusted.
    """
    env = make_env(seed=0, noise_sigma_mm=sigma_mm)
    truth = []
    for seed, expected in zip(seeds, expected_estimates):
        obs = env.reset(seed=int(seed))
        if not np.allclose(obs["hole_estimate"], expected, atol=1e-7):
            pytest.fail(
                f"episode seed {seed}: re-created hole estimate {obs['hole_estimate']} differs from the "
                f"stored {expected}; the stored episodes are not reproducible from their seeds, so the "
                "true hole position cannot be recovered for the leak check"
            )
        truth.append(np.asarray(first_info(env)["true_hole_xy"], dtype=np.float64))
    return np.stack(truth)


def _raw_episodes() -> list[dict]:
    files = sorted(RAW_DIR.glob("ep_*.npz"))
    if not files:
        pytest.skip("data/raw/ has no expert episodes yet (run make demos)")
    episodes = []
    for path in files:
        with np.load(path, allow_pickle=False) as npz:
            episodes.append({key: np.asarray(npz[key]) for key in npz.files} | {"file": path.name})
    if any("action" in ep and "action_clean" not in ep for ep in episodes):
        pytest.skip("data/raw/ holds legacy episodes from before docs/PROTOCOL.md §10.25 (single executed "
                    "'action', no 'action_clean'); regenerate them with expert.generate")
    return episodes


def test_raw_episode_files_do_not_store_the_true_hole_position():
    for ep in _raw_episodes():
        bad = [k for k in ep if FORBIDDEN in k or (("hole" in k) and k != "hole_estimate")]
        assert not bad, f"{ep['file']} stores {bad}; docs/PROTOCOL.md §4 lists the arrays a raw episode holds"


def test_no_raw_episode_array_equals_true_hole_xy():
    episodes = _raw_episodes()
    sigmas = {float(ep["sigma_mm"]) for ep in episodes}
    assert len(sigmas) == 1, f"raw episodes mix noise levels {sigmas}"
    seeds = [int(ep["seed"]) for ep in episodes]
    truth = _truth_for_seeds(seeds, sigmas.pop(), np.stack([ep["hole_estimate"][0] for ep in episodes]))
    for label, pick in (("first frame", lambda a: a[0]), ("episode mean", lambda a: a.mean(axis=0))):
        columns = np.stack([np.concatenate([pick(ep[k].astype(np.float64)) for k in RAW_ARRAYS]) for ep in episodes])
        leaks = find_leaking_columns(columns, truth)
        assert not leaks, f"raw episode column reproduces true_hole_xy ({label}): {leaks}"


def _real_dataset_frames() -> tuple[dict, dict[str, dict[str, np.ndarray]]]:
    manifest_path = REPO_ROOT / "data" / "manifest.json"
    if not manifest_path.exists():
        pytest.skip("data/manifest.json does not exist yet (run make datasets)")
    manifest = json.loads(manifest_path.read_text())
    frames: dict[str, dict[str, np.ndarray]] = {}
    for mode in ("touch", "notouch"):
        if manifest.get("format") == "npz_fallback":
            builder = require("data.build_datasets")
            frames[mode] = builder.read_npz_columns(REPO_ROOT / "data" / "npz" / mode)
        else:
            root = REPO_ROOT / "data" / "lerobot" / f"tactile_{mode}"
            if not root.exists():
                pytest.skip(f"{root.relative_to(REPO_ROOT).as_posix()} does not exist yet (run make datasets)")
            frames[mode] = read_lerobot_frames(root)
    return manifest, frames


def test_dataset_files_have_no_true_hole_column():
    _, frames = _real_dataset_frames()
    for mode, columns in frames.items():
        bad = [name for name in columns if FORBIDDEN in name or "info" in name.lower()]
        assert not bad, f"{mode} dataset has columns {bad}"
        features = {n for n in columns if n.startswith("observation") or n == "action"}
        assert features == set(FEATURE_KEYS), f"{mode} dataset features are {sorted(features)}"


def test_no_dataset_column_equals_true_hole_xy_across_episodes():
    manifest, frames = _real_dataset_frames()
    episodes = manifest["episodes"]
    sigmas = {float(ep["sigma_mm"]) for ep in episodes}
    assert len(sigmas) == 1, f"dataset mixes noise levels {sigmas}"
    seeds = [int(ep["seed"]) for ep in episodes]
    estimates = first_frame_per_episode(frames["touch"], "observation.environment_state")[:, :2]
    assert len(seeds) == len(estimates)
    truth = _truth_for_seeds(seeds, sigmas.pop(), estimates)
    for mode, columns in frames.items():
        for label, reducer in (("first frame", first_frame_per_episode), ("episode mean", mean_per_episode)):
            table = np.concatenate([reducer(columns, key).astype(np.float64) for key in FEATURE_KEYS], axis=1)
            leaks = find_leaking_columns(table, truth)
            assert not leaks, f"{mode} dataset column reproduces true_hole_xy ({label}): {leaks}"


def test_dataset_builder_source_only_uses_truth_for_auditing():
    """The builder may compare against a true position for its own audit, but the arrays it
    writes come from a fixed whitelist that does not include it."""
    schema = require("data.schema")
    assert set(schema.RAW_ARRAY_DIMS) == set(RAW_ARRAYS)
    assert set(schema.FEATURE_KEYS) == set(FEATURE_KEYS)
    hits = _forbidden_uses(REPO_ROOT / "data" / "schema.py")
    assert not hits, f"data/schema.py refers to the true hole position: {hits}"


# --------------------------------------------------------------------------- (d) policy inputs
def test_policy_runner_source_never_reads_true_hole_xy():
    """Scans every module of the training and inference path. Stand-alone development scripts
    in `dev/` folders are excluded (one plants a NaN `true_hole_xy` key as a negative control),
    and the test asserts that no pipeline module imports from a `dev` folder."""
    infer = REPO_ROOT / "policies" / "infer.py"
    if not infer.exists():
        pytest.skip("policies/infer.py has not landed yet")
    files = [p for p in sorted((REPO_ROOT / "policies").rglob("*.py"))
             if p.stat().st_size > 0 and "dev" not in p.relative_to(REPO_ROOT).parts]
    assert infer in files
    hits = [hit for path in files for hit in _forbidden_uses(path)]
    assert not hits, "policies/ refers to the true hole position:\n" + "\n".join(hits)
    dev_imports = {
        f"{path.relative_to(REPO_ROOT).as_posix()} imports {name}"
        for path in files for name in _imports(path) if ".dev" in f".{name}."
    }
    assert not dev_imports, f"pipeline modules import development scripts: {sorted(dev_imports)}"


def test_policy_runner_act_takes_only_obs():
    infer = require("policies.infer")
    runner_cls = require_attr(infer, ["PolicyRunner"])
    assert list(inspect.signature(runner_cls.act).parameters) == ["self", "obs"]
    required = [
        name for name, p in inspect.signature(runner_cls.__init__).parameters.items()
        if name != "self" and p.default is inspect.Parameter.empty
    ]
    assert required == ["run_dir", "obs_mode"]
    tree = ast.parse((REPO_ROOT / "policies" / "infer.py").read_text(encoding="utf-8"))
    info_names = [n.lineno for n in ast.walk(tree) if isinstance(n, (ast.Name, ast.arg))
                  and (getattr(n, "id", None) == "info" or getattr(n, "arg", None) == "info")]
    assert not info_names, f"policies/infer.py handles a variable named 'info' at lines {info_names}"


def test_policy_inputs_are_built_from_obs_only():
    infer = require("policies.infer")
    build = require_attr(infer, ["build_observation"])
    rng = np.random.default_rng(0)
    obs = _fake_obs(rng)
    for mode, allowed, dim in (("touch", set(OBS_SPEC), 26), ("notouch", {"state", "hole_estimate"}, 2)):
        guarded = GuardedObs(obs)
        guarded["true_hole_xy"] = np.array([9.0, 9.0], dtype=np.float32)   # planted; must be ignored
        out = build(guarded, mode)
        assert set(out) == {"observation.state", "observation.environment_state"}
        assert guarded.read <= allowed, f"{mode}: read {guarded.read - allowed}"
        assert out["observation.state"].shape == (4,) and out["observation.environment_state"].shape == (dim,)
        np.testing.assert_array_equal(out["observation.state"], obs["state"])
        np.testing.assert_array_equal(out["observation.environment_state"][:2], obs["hole_estimate"])
        assert not np.any(np.isclose(np.concatenate(list(out.values())), 9.0))
    touch = build(obs, "touch")["observation.environment_state"]
    np.testing.assert_array_equal(touch[2:20], obs["touch_taxels"])
    np.testing.assert_array_equal(touch[20:], obs["wrist_ft"])


def test_policy_runner_reset_accepts_an_optional_seed():
    """docs/PROTOCOL.md §10.11: `PolicyRunner.reset(seed: int | None = None)`."""
    infer = require("policies.infer")
    runner_cls = require_attr(infer, ["PolicyRunner"])
    params = inspect.signature(runner_cls.reset).parameters
    assert list(params) == ["self", "seed"], f"reset signature is {list(params)}"
    assert params["seed"].default is None


_checkpoints = find_checkpoints


def _rollout_actions(runner, observations: list[dict]) -> np.ndarray:
    import torch

    torch.manual_seed(0)
    runner.reset()
    return np.stack([runner.act(o) for o in observations])


def test_policy_runner_ignores_everything_outside_its_obs_mode():
    infer = require("policies.infer")
    runner_cls = require_attr(infer, ["PolicyRunner"])
    checkpoints = _checkpoints()
    if not checkpoints:
        pytest.skip("no trained checkpoint under runs/ yet (run the slow end-to-end test or a smoke training)")
    rng = np.random.default_rng(1)
    observations = [_fake_obs(rng) for _ in range(12)]
    for policy, mode, run_dir in checkpoints:
        runner = runner_cls(str(run_dir), mode)
        base = _rollout_actions(runner, observations)
        assert base.shape == (12, 3) and base.dtype == np.float32
        assert np.all(np.isfinite(base)) and np.all(np.abs(base) <= 0.005 + 1e-9)
        np.testing.assert_array_equal(base, _rollout_actions(runner, observations), err_msg="not reproducible")

        # A planted true hole position and an info dict in the observation change nothing.
        planted = [dict(o, true_hole_xy=np.array([0.5, 0.0], dtype=np.float32), info={"true_hole_xy": [0.5, 0.0]})
                   for o in observations]
        np.testing.assert_array_equal(base, _rollout_actions(runner, planted), err_msg=f"{policy}/{mode}")

        guarded = [GuardedObs(o) for o in observations]
        _rollout_actions(runner, guarded)
        read = set().union(*(g.read for g in guarded))
        changed = [dict(o, touch_taxels=o["touch_taxels"] + 5.0, wrist_ft=o["wrist_ft"] - 20.0) for o in observations]
        touched = _rollout_actions(runner, changed)
        if mode == "notouch":
            assert read <= {"state", "hole_estimate"}, f"{policy}/notouch read {read}"
            np.testing.assert_array_equal(base, touched, err_msg=f"{policy}/notouch depends on touch signals")
        else:
            assert read == set(OBS_SPEC), f"{policy}/touch read {read}"
            assert not np.array_equal(base, touched), f"{policy}/touch ignores the touch signals"


def test_evaluation_rollout_passes_only_obs_to_the_policy():
    path = REPO_ROOT / "eval" / "rollout.py"
    if not path.exists():
        pytest.skip("eval/rollout.py has not landed yet")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "act"]
    assert calls, "eval/rollout.py never calls policy.act"
    for call in calls:
        assert not call.keywords and len(call.args) == 1, f"line {call.lineno}: act() takes exactly the obs"
        assert isinstance(call.args[0], ast.Name) and call.args[0].id == "obs", f"line {call.lineno}"
