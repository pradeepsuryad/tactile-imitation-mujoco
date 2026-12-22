"""Shared training launcher for ACT and Diffusion Policy (docs/PROTOCOL.md §6 and §10.6).

Usage, from the repository root::

    python -m policies.train --policy {act,diffusion} --obs {touch,notouch} \
        --seed N --steps S --threads T [--dataset_root PATH] [--run_name NAME]

What it does:

1. Imports ``policies/<policy>/config.py`` and takes its ``policy_cli_args()``: the LeRobot
   ``--policy.*`` overrides, the same list for touch and no-touch.
2. Adds the dataset, training-episode list, steps, batch size, seed and output arguments
   and runs the LeRobot training entry point (``lerobot.scripts.lerobot_train``) in this
   process, after ``torch.set_num_threads(T)``.
3. Times every optimiser step and prints and records the measured steps per second.
4. Reloads the saved checkpoint and computes the loss on the held-out episodes.
5. Writes ``runs/<run>/train_metrics.json`` and copies it to ``results/train/<run>.json``.

A run whose name starts with ``_`` is a scratch run (benchmark or smoke test): it writes
under ``runs/_scratch/`` and never writes into ``results/``.

Train and held-out episodes come from ``data/manifest.json`` (docs/PROTOCOL.md §5) for the two
project datasets, and from a manifest next to any other ``--dataset_root`` (or ``--manifest``);
see ``split_sources``. The held-out episodes are never passed to the optimiser.

Before training, the normalisation statistics are checked: if any channel of the inputs or
the action is constant (``std == 0`` or ``max == min``) the launcher exits with code 3,
because LeRobot's normaliser would scale that channel by 1e8. ``--allow_degenerate_stats``
overrides the check and records the affected channels in the metrics file. Masked channels
(docs/PROTOCOL.md §10.10: std 1e6, min -1e6, max 1e6) are accepted and listed in the metrics.

For the two project datasets the folder is first checked against ``data/manifest.json``
(``folder_sha256``); a folder that differs exits with code 4 and nothing is created.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = Path("runs")
SCRATCH_DIR = RUNS_DIR / "_scratch"
RESULTS_TRAIN_DIR = Path("results") / "train"
MANIFEST_PATH = Path("data") / "manifest.json"
DATASET_ROOTS = {
    "touch": Path("data") / "lerobot" / "tactile_touch",
    "notouch": Path("data") / "lerobot" / "tactile_notouch",
}
POLICIES = ("act", "diffusion")
OBS_MODES = ("touch", "notouch")
DEFAULT_BATCH_SIZE = 64
HELD_OUT_FRACTION = 0.1
SPLIT_SEED = 0
FINAL_LOSS_WINDOW = 50
METRICS_FILENAME = "train_metrics.json"
# Features that go through LeRobot's normaliser (docs/PROTOCOL.md §5).
NORMALISED_KEYS = ("observation.state", "observation.environment_state", "action")
EXIT_USAGE = 2
EXIT_DEGENERATE_STATS = 3
EXIT_DATASET_MISMATCH = 4
# docs/PROTOCOL.md §10.10: a masked channel has mean 0, std 1e6, min -1e6, max 1e6.
MASK_SCALE = 1e6
PRETRAINED_SUBDIR = Path("checkpoints") / "last" / "pretrained_model"
FAST_DATA_PROOF = Path("results") / "proofs" / "fastdata_proof.json"

_TRAIN_KEYS = ("train", "train_episodes", "train_episode_ids", "train_ids")
_HELD_OUT_KEYS = (
    "heldout",
    "held_out",
    "holdout",
    "val",
    "valid",
    "validation",
    "eval",
    "test",
    "heldout_episodes",
    "held_out_episodes",
    "val_episodes",
    "heldout_episode_ids",
    "held_out_episode_ids",
    "val_episode_ids",
)


# --------------------------------------------------------------------------------------
# Small pure helpers (unit-testable without LeRobot)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EpisodeSplit:
    """Episode indices (LeRobot ``episode_index`` values) for training and held-out data."""

    train: tuple[int, ...]
    held_out: tuple[int, ...]
    source: str


@dataclass
class TrainTrace:
    """Per-step timing and loss collected while the LeRobot loop runs."""

    loop_start: float | None = None
    step_end: list[float] = field(default_factory=list)
    loss: list[float] = field(default_factory=list)
    # Scalar loss terms reported by the policy per step (ACT: l1_loss, kld_loss).
    terms: list[dict[str, float]] = field(default_factory=list)


def is_scratch_run(run_name: str) -> bool:
    """A run whose name starts with ``_`` never writes into ``results/``."""
    return run_name.startswith("_")


def default_run_name(policy: str, obs: str, seed: int) -> str:
    return f"{policy}_{obs}_s{seed}"


def resolve_run_dir(run_name: str) -> Path:
    """``runs/<run>/`` for real runs, ``runs/_scratch/<run>/`` for scratch runs."""
    if not run_name or "/" in run_name or "\\" in run_name or run_name in (".", ".."):
        raise ValueError(f"invalid run name: {run_name!r}")
    return (SCRATCH_DIR if is_scratch_run(run_name) else RUNS_DIR) / run_name


def derive_split(n_episodes: int, fraction: float = HELD_OUT_FRACTION, seed: int = SPLIT_SEED) -> EpisodeSplit:
    """Deterministic by-episode split, used only when no manifest split applies
    (synthetic development datasets)."""
    if n_episodes < 2:
        raise ValueError("need at least 2 episodes to hold some out")
    perm = np.random.default_rng(seed).permutation(n_episodes)
    n_held = max(1, int(round(n_episodes * fraction)))
    held = sorted(int(i) for i in perm[:n_held])
    train = sorted(int(i) for i in perm[n_held:])
    return EpisodeSplit(tuple(train), tuple(held), f"derived(seed={seed},fraction={fraction})")


def _find_split_in(obj: Any) -> tuple[list[int], list[int]] | None:
    """Search a JSON object for a dict holding a train list and a held-out list."""
    if isinstance(obj, dict):
        train_key = next((k for k in _TRAIN_KEYS if isinstance(obj.get(k), list)), None)
        held_key = next((k for k in _HELD_OUT_KEYS if isinstance(obj.get(k), list)), None)
        if train_key and held_key:
            return [int(i) for i in obj[train_key]], [int(i) for i in obj[held_key]]
        for value in obj.values():
            found = _find_split_in(value)
            if found is not None:
                return found
    return None


def validate_split(split: EpisodeSplit, n_episodes: int) -> None:
    """Train and held-out must be disjoint, in range and non-empty."""
    train, held = set(split.train), set(split.held_out)
    if not train or not held:
        raise ValueError(f"empty split from {split.source}: {len(train)} train, {len(held)} held-out")
    if train & held:
        raise ValueError(f"train and held-out episodes overlap ({split.source}): {sorted(train & held)[:5]}")
    bad = [i for i in train | held if i < 0 or i >= n_episodes]
    if bad:
        raise ValueError(f"episode ids outside 0..{n_episodes - 1} in {split.source}: {sorted(bad)[:5]}")


def dataset_episode_count(dataset_root: Path) -> int:
    info = json.loads((dataset_root / "meta" / "info.json").read_text())
    return int(info["total_episodes"])


def is_default_dataset_root(dataset_root: Path) -> bool:
    """True for the two project datasets (``data/lerobot/tactile_{touch,notouch}``)."""
    resolved = Path(dataset_root).resolve()
    return any(resolved == (REPO_ROOT / root).resolve() for root in DATASET_ROOTS.values())


def _dataset_prefix(dataset_root: Path) -> str:
    """``<prefix>`` of a dataset folder named ``<prefix>touch`` or ``<prefix>notouch``."""
    name = dataset_root.name
    for suffix in ("notouch", "touch"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _names_dataset(obj: Any, dataset_name: str) -> bool:
    """True if a JSON object holds a string (a root path or repo id) ending in ``dataset_name``."""
    if isinstance(obj, str):
        return obj.rstrip("/").split("/")[-1] == dataset_name
    if isinstance(obj, dict):
        return any(_names_dataset(v, dataset_name) for v in obj.values())
    if isinstance(obj, list):
        return any(_names_dataset(v, dataset_name) for v in obj)
    return False


def split_sources(dataset_root: Path, manifest_path: Path | None = None) -> list[tuple[Path, bool]]:
    """Files that may hold the split of ``dataset_root``, in order, as ``(path, must_name_dataset)``.

    - An explicit ``manifest_path`` (``--manifest``) is the only source.
    - Otherwise a ``split.json`` inside the dataset comes first. Then, for the two project
      datasets, the project manifest ``data/manifest.json``; for any other dataset, a manifest
      next to it (``<parent>/<prefix>manifest.json`` as written by ``data.build_datasets``,
      ``<parent>/manifest.json``, then any ``<parent>/*manifest.json``), accepted only if it
      names this dataset (a ``root`` or ``repo_id`` ending in the folder name). The project
      manifest is never used for another dataset, so a foreign dataset cannot silently
      receive the project's split.
    """
    if manifest_path is not None:
        return [(Path(manifest_path), False)]
    sources = [(dataset_root / "split.json", False), (dataset_root / "meta" / "split.json", False)]
    if is_default_dataset_root(dataset_root):
        return [*sources, (MANIFEST_PATH, False)]
    project_manifest = (REPO_ROOT / MANIFEST_PATH).resolve()
    parent = dataset_root.parent
    names = [f"{_dataset_prefix(dataset_root)}manifest.json", "manifest.json"]
    nearby = [parent / n for n in names] + (sorted(parent.glob("*manifest.json")) if parent.is_dir() else [])
    seen: set[Path] = set()
    for path in nearby:
        resolved = path.resolve()
        if resolved in seen or resolved == project_manifest:
            continue
        seen.add(resolved)
        sources.append((path, True))
    return sources


def load_episode_split(dataset_root: Path, manifest_path: Path | None = None) -> EpisodeSplit:
    """Resolve the train / held-out episode lists for a dataset (sources: ``split_sources``).

    A dataset whose folder name starts with ``_`` (synthetic development data) may fall
    back to a derived split; any other dataset without a recorded split is an error.
    """
    n_episodes = dataset_episode_count(dataset_root)
    is_synthetic = dataset_root.name.startswith("_")
    sources = split_sources(dataset_root, manifest_path)
    candidates = [path for path, _ in sources]
    for path, must_name_dataset in sources:
        if not path.is_file():
            if manifest_path is not None:
                raise FileNotFoundError(f"--manifest {path} does not exist")
            continue
        content = json.loads(path.read_text())
        if must_name_dataset and not _names_dataset(content, dataset_root.name):
            continue
        found = _find_split_in(content)
        if found is None and manifest_path is not None:
            raise ValueError(f"--manifest {path} holds no train/held-out split")
        if found is not None:
            split = EpisodeSplit(tuple(sorted(found[0])), tuple(sorted(found[1])), str(path.as_posix()))
            validate_split(split, n_episodes)
            return split
    if not is_synthetic:
        raise FileNotFoundError(
            f"no train/held-out episode split found for {dataset_root} (looked in {[str(c) for c in candidates]})"
        )
    split = derive_split(n_episodes)
    validate_split(split, n_episodes)
    return split


def check_dataset_folder(dataset_root: Path, manifest_path: Path) -> tuple[bool, str, str | None]:
    """Is ``dataset_root`` byte-for-byte the folder the manifest describes?

    The split and the normalisation statistics in the manifest were computed for exactly those
    files, so a project dataset that differs from it must not be trained on. Uses the dataset
    builder's ``folder_matches_manifest``. Returns ``(ok, reason, folder_sha256 or None)``.
    """
    from data.build_datasets import folder_matches_manifest

    ok, reason = folder_matches_manifest(dataset_root, manifest_path)
    sha = None
    if ok:
        manifest = json.loads(Path(manifest_path).read_text())
        for variant in manifest.get("datasets", {}).values():
            root = Path(variant["root"])
            if root.resolve() == dataset_root.resolve() or root.name == dataset_root.name:
                sha = variant.get("folder_sha256")
                break
    return ok, reason, sha


class DegenerateStatsError(ValueError):
    """A normalised channel is constant in the statistics a run would use."""


def find_degenerate_channels(
    stats: dict[str, Any],
    keys: Sequence[str] = NORMALISED_KEYS,
    names: dict[str, Sequence[str] | None] | None = None,
) -> list[str]:
    """List the channels whose normalisation statistics are constant.

    LeRobot normalises with ``(x - mean) / (std + 1e-8)`` (MEAN_STD) or divides by
    ``max - min`` replaced by ``1e-8`` when it is zero (MIN_MAX), with no clamp. A channel
    that is constant in the training data (``std == 0`` or ``max == min``) therefore turns
    any later deviation into a value of order 1e8 at the network input. Such a channel is
    reported here as ``"<feature>[<index>] (<name>): std=0 / max==min"``.

    ``stats`` maps a feature key to a dict of per-channel arrays (``mean``, ``std``,
    ``min``, ``max``); values may be lists, numpy arrays or CPU tensors.
    """
    found: list[str] = []
    for key in keys:
        entry = stats.get(key)
        if not entry:
            continue
        std = np.asarray(entry["std"], dtype=np.float64).reshape(-1) if "std" in entry else None
        lo = np.asarray(entry["min"], dtype=np.float64).reshape(-1) if "min" in entry else None
        hi = np.asarray(entry["max"], dtype=np.float64).reshape(-1) if "max" in entry else None
        n = next((len(a) for a in (std, lo, hi) if a is not None), 0)
        channel_names = list((names or {}).get(key) or [])
        for i in range(n):
            reasons = []
            if std is not None and not std[i] > 0.0:  # also catches NaN
                reasons.append(f"std={std[i]:g}")
            if lo is not None and hi is not None and not hi[i] > lo[i]:
                reasons.append(f"max==min ({lo[i]:g})")
            if reasons:
                label = f" ({channel_names[i]})" if i < len(channel_names) else ""
                found.append(f"{key}[{i}]{label}: {', '.join(reasons)}")
    return found


def find_masked_channels(stats: dict[str, Any], keys: Sequence[str] = NORMALISED_KEYS) -> dict[str, list[int]]:
    """Channels carrying the docs/PROTOCOL.md §10.10 mask (std 1e6, min -1e6, max 1e6).

    Masked statistics are not degenerate: they map any reading to about 0 under both
    MEAN_STD and MIN_MAX, so ``find_degenerate_channels`` accepts them. They are listed
    in the metrics file for provenance.
    """
    out: dict[str, list[int]] = {}
    for key in keys:
        entry = stats.get(key)
        if not entry or "std" not in entry:
            continue
        std = np.asarray(entry["std"], dtype=np.float64).reshape(-1)
        idx = [int(i) for i in np.flatnonzero(std >= MASK_SCALE)]
        if idx:
            out[key] = idx
    return out


def smallest_std(stats: dict[str, Any], keys: Sequence[str] = NORMALISED_KEYS) -> dict[str, tuple[int, float]]:
    """Per feature, the channel with the smallest standard deviation: ``(index, std)``."""
    out: dict[str, tuple[int, float]] = {}
    for key in keys:
        entry = stats.get(key)
        if entry and "std" in entry:
            std = np.asarray(entry["std"], dtype=np.float64).reshape(-1)
            if std.size:
                out[key] = (int(np.argmin(std)), float(np.min(std)))
    return out


def load_dataset_stats(dataset_root: Path) -> tuple[dict[str, Any], dict[str, Sequence[str] | None]]:
    """Read ``meta/stats.json`` and the per-channel names from ``meta/info.json``."""
    stats = json.loads((dataset_root / "meta" / "stats.json").read_text())
    features = json.loads((dataset_root / "meta" / "info.json").read_text()).get("features", {})
    names = {key: ft.get("names") for key, ft in features.items() if isinstance(ft.get("names"), list)}
    return stats, names


def load_policy_config_module(policy: str) -> Any:
    """Import ``policies.<policy>.config``; it must define ``policy_cli_args() -> list[str]``."""
    module = importlib.import_module(f"policies.{policy}.config")
    if not callable(getattr(module, "policy_cli_args", None)):
        raise AttributeError(f"policies/{policy}/config.py must define policy_cli_args() -> list[str]")
    return module


def build_lerobot_args(
    policy_args: Sequence[str],
    dataset_root: Path,
    train_episodes: Sequence[int],
    run_dir: Path,
    run_name: str,
    steps: int,
    batch_size: int,
    seed: int,
    device: str = "cpu",
    save_every: int = 0,
    num_workers: int = 0,
) -> list[str]:
    """Full argument list for the LeRobot training entry point.

    Everything here is identical across conditions except the dataset root, the seed and
    the output directory. By default data loading runs in the training process
    (``num_workers=0``) so a run uses exactly the thread budget it was given, and the only
    checkpoint is written after the last step (``save_every=0``). On CUDA, LeRobot's own
    determinism switches are set (cuDNN deterministic, no benchmark, TF32 off).
    """
    episodes = "[" + ",".join(str(int(i)) for i in train_episodes) + "]"
    log_freq = 50 if steps >= 500 else 10
    args = [
        *policy_args,
        f"--policy.device={device}",
        "--policy.push_to_hub=false",
        f"--dataset.repo_id=local/{dataset_root.name}",
        f"--dataset.root={dataset_root.as_posix()}",
        f"--dataset.episodes={episodes}",
        f"--output_dir={run_dir.as_posix()}",
        f"--job_name={run_name}",
        f"--steps={steps}",
        f"--batch_size={batch_size}",
        f"--seed={seed}",
        f"--num_workers={num_workers}",
        "--save_checkpoint=true",
        f"--save_freq={save_every if save_every > 0 else steps}",
        "--env_eval_freq=0",
        "--eval_steps=0",
        f"--log_freq={log_freq}",
        "--trackio.enable=false",
    ]
    if device == "cuda":
        args += ["--cudnn_deterministic=true", "--tf32=false"]
    return args


def resolve_device(requested: str) -> str:
    """``cpu``, ``cuda``, or ``auto`` (CUDA when available, else CPU)."""
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested but torch.cuda.is_available() is False")
    return requested


def configure_cuda_determinism(warn_only: bool = False) -> dict[str, Any]:
    """Deterministic CUDA settings; each entry records the value set and whether it took.

    ``CUBLAS_WORKSPACE_CONFIG`` must be in the environment before the first cuBLAS call; the
    launcher sets it before importing torch. LeRobot sets cuDNN determinism and TF32 again
    from ``--cudnn_deterministic=true --tf32=false`` (see ``build_lerobot_args``).
    """
    import torch

    flags: dict[str, Any] = {}

    def attempt(name: str, fn: Any, value: Any) -> None:
        try:
            fn()
            flags[name] = {"value": value, "ok": True}
        except Exception as exc:  # noqa: BLE001 - recorded, not hidden
            flags[name] = {"value": value, "ok": False, "error": f"{type(exc).__name__}: {exc}"}

    # cuBLAS reads the variable when CUDA (and its first cuBLAS handle) initialises, so it only
    # takes effect if CUDA was not initialised before this point.
    cuda_initialised = bool(torch.cuda.is_available() and torch.cuda.is_initialized())
    flags["CUBLAS_WORKSPACE_CONFIG"] = {
        "value": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "ok": os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8" and not cuda_initialised,
        "cuda_initialised_before": cuda_initialised,
    }
    attempt("use_deterministic_algorithms", lambda: torch.use_deterministic_algorithms(True, warn_only=warn_only),
            {"enabled": True, "warn_only": warn_only})
    attempt("cudnn.deterministic", lambda: setattr(torch.backends.cudnn, "deterministic", True), True)
    attempt("cudnn.benchmark", lambda: setattr(torch.backends.cudnn, "benchmark", False), False)
    attempt("cuda.matmul.allow_tf32", lambda: setattr(torch.backends.cuda.matmul, "allow_tf32", False), False)
    attempt("cudnn.allow_tf32", lambda: setattr(torch.backends.cudnn, "allow_tf32", False), False)
    return flags


def read_back_determinism() -> dict[str, Any]:
    """The determinism-related torch settings as they are now (read after training)."""
    import torch

    return {
        "deterministic_algorithms_enabled": torch.are_deterministic_algorithms_enabled(),
        "deterministic_algorithms_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cudnn.deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn.benchmark": bool(torch.backends.cudnn.benchmark),
        "cuda.matmul.allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn.allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def environment_info(device: str) -> dict[str, Any]:
    """Device and library versions for the metrics file."""
    import lerobot
    import torch

    cuda_ok = torch.cuda.is_available()
    return {
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if (device == "cuda" and cuda_ok) else None,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "lerobot_version": lerobot.__version__,
    }


def resume_mismatches(saved_config: dict[str, Any], **requested: Any) -> list[str]:
    """Differences between a checkpoint's ``train_config.json`` and the resume command line.

    ``requested`` may hold ``steps``, ``seed``, ``batch_size`` (top-level keys) and ``device``
    (``policy.device``). Resuming a CUDA run on the CPU, or with another step count, would not
    continue the same computation, so any difference is refused.
    """
    found = []
    for key, value in requested.items():
        saved = (saved_config.get("policy") or {}).get("device") if key == "device" else saved_config.get(key)
        if saved != value:
            found.append(f"the run was started with {key}={saved!r}, not {value!r}")
    return found


def fast_data_resume_mismatch(sessions: Sequence[dict[str, Any]], requested: bool) -> str | None:
    """Why ``--fast_data`` = ``requested`` may not continue a run whose earlier sessions are ``sessions``
    (from the checkpoint's ``train_trace.json``), or ``None``.

    docs/PROTOCOL.md §10.27 allows the fast data path for all runs or for none, so every session of a
    run must use the same setting. A session that did not record it is refused too: then nothing
    shows that the run is all-or-none.
    """
    if not sessions:
        return "the checkpoint records no earlier session, so its fast_data setting is unknown"
    recorded = [s.get("fast_data") for s in sessions]
    if any(v is None for v in recorded):
        return "the checkpoint does not record fast_data for every earlier session"
    if any(bool(v) != bool(requested) for v in recorded):
        return (f"the run was started with fast_data={bool(recorded[0])!r}, not {bool(requested)!r} "
                "(the fast data path is used for a whole run or not at all)")
    return None


def steps_per_second(step_end: Sequence[float]) -> tuple[float | None, int]:
    """Throughput of the optimisation loop from per-step end times.

    The interval between two step ends covers one whole loop iteration (data loading,
    preprocessing, forward, backward, optimiser step). The first few steps are skipped as
    warm-up. Returns ``(steps_per_s, n_warmup_steps_skipped)``.
    """
    n = len(step_end)
    if n < 2:
        return None, 0
    warmup = max(1, min(10, n // 5))
    elapsed = step_end[-1] - step_end[warmup - 1]
    if elapsed <= 0:
        return None, warmup
    return (n - warmup) / elapsed, warmup


def config_hash(train_config: dict[str, Any]) -> str:
    """Hash of the resolved LeRobot training configuration with the fields that are
    allowed to differ between runs of one policy removed: dataset location, input and
    output feature shapes, seed, output directory and job name."""
    cfg = json.loads(json.dumps(train_config))
    # Also removed: settings that do not change the computation (checkpoint interval, resume
    # flag, data-loader worker count), so a resumed run hashes like an uninterrupted one.
    for key in ("output_dir", "job_name", "seed", "checkpoint_path", "resume", "save_freq", "num_workers",
                "prefetch_factor", "persistent_workers"):
        cfg.pop(key, None)
    dataset = cfg.get("dataset") or {}
    for key in ("repo_id", "root"):
        dataset.pop(key, None)
    policy = cfg.get("policy") or {}
    for key in ("input_features", "output_features", "pretrained_path", "repo_id"):
        policy.pop(key, None)
    blob = json.dumps(_canonical_numbers(cfg), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _canonical_numbers(obj: Any) -> Any:
    """Booleans and integers as floats, recursively.

    LeRobot's resume re-parses the saved ``train_config.json`` and writes some fields back with a
    different JSON type but the same value (``1800`` becomes ``1800.0``, ``false`` becomes ``0``),
    so the hash compares values, not JSON number types.
    """
    if isinstance(obj, dict):
        return {k: _canonical_numbers(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_canonical_numbers(v) for v in obj]
    if isinstance(obj, (bool, int, float)):
        return float(obj)
    return obj


def final_loss_terms(terms: Sequence[dict[str, float]], window: int = FINAL_LOSS_WINDOW) -> dict[str, float]:
    """Mean of each per-step loss term over the last ``window`` optimiser steps."""
    tail = list(terms[-window:])
    keys = sorted({k for step in tail for k in step})
    return {k: float(np.mean([step[k] for step in tail if k in step])) for k in keys}


def final_train_loss(losses: Sequence[float], window: int = FINAL_LOSS_WINDOW) -> tuple[float, int]:
    """Mean training loss over the last ``window`` optimiser steps (or all, if fewer)."""
    if not losses:
        raise ValueError("no training steps were recorded")
    tail = list(losses[-window:])
    return float(np.mean(tail)), len(tail)


# --------------------------------------------------------------------------------------
# LeRobot calls
# --------------------------------------------------------------------------------------


class StopTraining(Exception):
    """Raised by the ``--stop_after`` test hook to simulate an interrupted run."""


TRACE_FILENAME = "train_trace.json"


def load_checkpoint_trace(run_dir: Path) -> dict[str, Any]:
    """Loss history saved with the last checkpoint (written by ``run_lerobot_training``)."""
    path = run_dir / "checkpoints" / "last" / TRACE_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"cannot resume: {path} is missing (no checkpoint written by this launcher)")
    return json.loads(path.read_text())


def run_lerobot_training(
    lerobot_args: Sequence[str],
    allow_degenerate_stats: bool = False,
    previous: dict[str, Any] | None = None,
    stop_after: int = 0,
    session: dict[str, Any] | None = None,
    fast_data: bool = False,
) -> TrainTrace:
    """Run the LeRobot training entry point in this process and time every step.

    The statistics LeRobot hands to the normaliser are checked at the point of use: a
    constant channel raises ``DegenerateStatsError`` before the first optimiser step.
    Every checkpoint LeRobot writes also gets ``train_trace.json`` (the per-step losses so
    far, including earlier sessions given in ``previous``), so a resumed run reports the
    same loss history as an uninterrupted one. ``stop_after`` > 0 stops before optimiser
    step ``stop_after + 1`` of this session (test hook for interrupted runs). ``fast_data``
    wraps the training dataset in ``policies.fastdata`` (docs/PROTOCOL.md §10.27: same items, same
    sampler and loader, so the same samples in the same order; speed only).
    """
    import lerobot.scripts.lerobot_train as lerobot_train

    from policies import fastdata

    trace = TrainTrace()
    previous = previous or {"loss": [], "terms": [], "sessions": [], "n_resumes": -1}
    original_update = lerobot_train.update_policy
    original_processors = lerobot_train.make_pre_post_processors
    original_save = lerobot_train.save_checkpoint
    session_start = time.perf_counter()

    def traced_save(checkpoint_dir: Any, step: int, *args: Any, **kwargs: Any) -> Any:
        out = original_save(checkpoint_dir, step, *args, **kwargs)
        sessions = [*previous["sessions"], {**(session or {}), "steps_done": len(trace.loss),
                                            "wall_s": time.perf_counter() - session_start}]
        payload = {
            "step": int(step),
            "loss": [*previous["loss"], *trace.loss],
            "terms": [*previous["terms"], *trace.terms],
            "n_resumes": previous["n_resumes"] + 1,
            "sessions": sessions,
        }
        if len(payload["loss"]) != int(step):
            raise RuntimeError(f"loss history has {len(payload['loss'])} entries at checkpoint step {step}")
        (Path(checkpoint_dir) / TRACE_FILENAME).write_text(json.dumps(payload))
        return out

    def checked_processors(*args: Any, **kwargs: Any) -> Any:
        stats = kwargs.get("dataset_stats")
        if stats is not None and not allow_degenerate_stats:
            degenerate = find_degenerate_channels(stats)
            if degenerate:
                raise DegenerateStatsError("constant channels in the normaliser statistics: " + "; ".join(degenerate))
        return original_processors(*args, **kwargs)

    def timed_update(train_metrics: Any, *args: Any, **kwargs: Any) -> Any:
        if stop_after and len(trace.loss) >= stop_after:
            raise StopTraining(f"stopped before step {len(previous['loss']) + len(trace.loss) + 1} (--stop_after)")
        if trace.loop_start is None:
            trace.loop_start = time.perf_counter()
        out = original_update(train_metrics, *args, **kwargs)
        trace.step_end.append(time.perf_counter())
        trace.loss.append(float(out[0].loss.val))
        output_dict = out[1] if isinstance(out[1], dict) else {}
        trace.terms.append({k: float(v) for k, v in output_dict.items() if isinstance(v, (int, float))})
        return out

    saved_argv = sys.argv
    lerobot_train.update_policy = timed_update
    lerobot_train.make_pre_post_processors = checked_processors
    lerobot_train.save_checkpoint = traced_save
    sys.argv = ["lerobot-train", *lerobot_args]
    try:
        with fastdata.patched(lerobot_train, enabled=fast_data):
            lerobot_train.main()
    finally:
        sys.argv = saved_argv
        lerobot_train.update_policy = original_update
        lerobot_train.make_pre_post_processors = original_processors
        lerobot_train.save_checkpoint = original_save
    return trace


def load_policy_and_processors(pretrained_dir: Path, device: str = "cpu") -> tuple[Any, Any, Any]:
    """Load a saved policy with its pre- and post-processor (normalisation statistics
    are stored with the checkpoint). Shared with ``policies.infer``.

    Weights and the preprocessor's device step are mapped to ``device`` whatever device the
    checkpoint was trained on (``config.json`` may say ``cuda``); the postprocessor returns CPU
    tensors."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    config = PreTrainedConfig.from_pretrained(pretrained_dir)
    config.device = device
    policy = get_policy_class(config.type).from_pretrained(pretrained_dir, config=config)
    preprocessor, postprocessor = make_pre_post_processors(
        config,
        pretrained_path=pretrained_dir,
        preprocessor_overrides={"device_processor": {"device": device}},
        # The saved postprocessor's device step may say cuda (a GPU-trained run). Its output is
        # always moved to the CPU, as LeRobot does by default, so a cuda checkpoint loads anywhere.
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    policy.eval()
    return policy, preprocessor, postprocessor


def compute_val_loss(
    pretrained_dir: Path,
    dataset_root: Path,
    held_out_episodes: Sequence[int],
    batch_size: int,
    seed: int,
    device: str = "cpu",
) -> tuple[float, int]:
    """Mean loss of the saved checkpoint over the held-out episodes, in eval mode.

    Same convention as LeRobot's own held-out evaluation: ``policy.eval()`` and the mean
    of the per-batch training objective. For ACT in eval mode this is the L1 action loss
    with the latent set to the prior mean. For Diffusion Policy the noise is sampled, so
    the generator is seeded to make the number reproducible.
    Returns ``(val_loss, n_frames)``.
    """
    import torch
    from lerobot.datasets import EpisodeAwareSampler, LeRobotDataset
    from lerobot.datasets.factory import resolve_delta_timestamps

    policy, preprocessor, _ = load_policy_and_processors(pretrained_dir, device=device)
    repo_id = f"local/{dataset_root.name}"
    probe = LeRobotDataset(repo_id, root=dataset_root.as_posix(), episodes=list(held_out_episodes))
    delta_timestamps = resolve_delta_timestamps(policy.config, probe.meta)
    dataset = LeRobotDataset(
        repo_id,
        root=dataset_root.as_posix(),
        episodes=list(held_out_episodes),
        delta_timestamps=delta_timestamps,
    )
    frames = list(
        EpisodeAwareSampler(
            dataset.meta.episodes["dataset_from_index"],
            dataset.meta.episodes["dataset_to_index"],
            episode_indices_to_use=dataset.episodes,
            drop_n_first_frames=getattr(policy.config, "drop_n_first_frames", 0),
            drop_n_last_frames=getattr(policy.config, "drop_n_last_frames", 0),
            absolute_to_relative_idx=dataset.absolute_to_relative_idx,
        )
    )
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(dataset, frames), batch_size=batch_size, shuffle=False, num_workers=0
    )
    torch.manual_seed(seed)
    total, count = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            n = int(batch["action"].shape[0])
            loss, _ = policy(preprocessor(batch))
            total += float(loss.item()) * n
            count += n
    if count == 0:
        raise ValueError("held-out set produced no frames")
    return total / count, count


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------


def _fast_data_info() -> dict[str, Any] | None:
    from policies import fastdata

    return json.loads(json.dumps(fastdata.LAST_INFO, default=str)) or None


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", required=True, choices=POLICIES)
    parser.add_argument("--obs", required=True, choices=OBS_MODES)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--dataset_root", type=str, default=None, help="override the dataset for --obs")
    parser.add_argument("--run_name", type=str, default=None, help="default: {policy}_{obs}_s{seed}")
    parser.add_argument("--batch_size", type=int, default=None, help="default: the policy's BATCH_SIZE (64)")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing non-scratch run directory")
    parser.add_argument("--skip_val", action="store_true", help="skip the held-out loss (val_loss = null)")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu",
                        help="training device; cuda turns on deterministic CUDA settings (default cpu)")
    parser.add_argument("--save_every", type=int, default=0,
                        help="write a checkpoint every N steps (default 0: only after the last step)")
    parser.add_argument("--resume", action="store_true",
                        help="continue an interrupted run from runs/<run>/checkpoints/last (exact resume)")
    parser.add_argument("--num_workers", type=int, default=0, help="data-loader worker processes (default 0)")
    parser.add_argument("--allow_nondeterministic_ops", action="store_true",
                        help="cuda only: warn instead of failing on an op without a deterministic kernel")
    parser.add_argument("--fast_data", action="store_true",
                        help="in-memory training dataset (policies.fastdata, docs/PROTOCOL.md §10.27); speed only")
    parser.add_argument("--stop_after", type=int, default=0, help=argparse.SUPPRESS)  # test hook: interruption
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="file holding the train/held-out split (default: data/manifest.json for the project datasets, "
        "otherwise a manifest next to --dataset_root that names it)",
    )
    parser.add_argument(
        "--allow_degenerate_stats",
        action="store_true",
        help="train even if a normalised channel is constant in the dataset statistics (recorded in the metrics)",
    )
    args = parser.parse_args(argv)
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    if args.threads < 1:
        parser.error("--threads must be at least 1")
    if args.save_every < 0 or args.num_workers < 0 or args.stop_after < 0:
        parser.error("--save_every, --num_workers and --stop_after must be >= 0")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    wall_start = time.perf_counter()
    os.chdir(REPO_ROOT)

    # Thread budget, set before torch is imported and again through the torch API.
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(args.threads)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if args.device in ("cuda", "auto"):
        # Needed by deterministic cuBLAS; must be set before the first CUDA call.
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    try:
        device = resolve_device(args.device)
    except RuntimeError as exc:
        print(f"[train] {exc}", file=sys.stderr)
        return EXIT_USAGE
    determinism = configure_cuda_determinism(args.allow_nondeterministic_ops) if device == "cuda" else None

    run_name = args.run_name or default_run_name(args.policy, args.obs, args.seed)
    scratch = is_scratch_run(run_name)
    run_dir = resolve_run_dir(run_name)
    dataset_root = Path(args.dataset_root) if args.dataset_root else DATASET_ROOTS[args.obs]
    if not (dataset_root / "meta" / "info.json").is_file():
        print(f"[train] dataset not found: {dataset_root}", file=sys.stderr)
        return EXIT_USAGE

    # A project dataset must be exactly the folder its manifest describes (split and statistics
    # were computed for those files). Scratch datasets (any other root) are not checked.
    manifest_override = Path(args.manifest) if args.manifest else None
    folder_check: dict[str, Any] = {"checked": False}
    if is_default_dataset_root(dataset_root):
        manifest_used = manifest_override or MANIFEST_PATH
        ok, reason, folder_sha = check_dataset_folder(dataset_root, manifest_used)
        folder_check = {"checked": True, "manifest": manifest_used.as_posix(), "folder_sha256": folder_sha,
                        "result": reason}
        if not ok:
            print(
                f"[train] refusing to train: {dataset_root} does not match {manifest_used.as_posix()} ({reason}). "
                "Rebuild the datasets (python -m data.build_datasets --overwrite) so folder and manifest agree.",
                file=sys.stderr,
            )
            return EXIT_DATASET_MISMATCH
        print(f"[train] dataset folder matches {manifest_used.as_posix()}: folder_sha256={folder_sha}")

    module = load_policy_config_module(args.policy)
    policy_args = list(module.policy_cli_args())
    batch_size = args.batch_size or int(getattr(module, "BATCH_SIZE", DEFAULT_BATCH_SIZE))
    split = load_episode_split(dataset_root, manifest_override)

    # Fail fast, before anything is created or replaced, if a normalised channel is constant
    # in the dataset statistics (see find_degenerate_channels).
    stats, channel_names = load_dataset_stats(dataset_root)
    degenerate = find_degenerate_channels(stats, names=channel_names)
    for key, (index, value) in smallest_std(stats).items():
        print(f"[train] smallest std in {key}: channel {index} = {value:.3e}")
    if degenerate:
        for line in degenerate:
            print(f"[train] constant channel in {dataset_root}/meta/stats.json: {line}", file=sys.stderr)
        if not args.allow_degenerate_stats:
            print(
                f"[train] refusing to train: {len(degenerate)} constant channel(s) would be scaled by 1e8 "
                "by the normaliser. Fix the statistics, or pass --allow_degenerate_stats to proceed anyway "
                "(recorded in the metrics file).",
                file=sys.stderr,
            )
            return EXIT_DEGENERATE_STATS

    previous: dict[str, Any] | None = None
    if args.resume:
        if not (run_dir / PRETRAINED_SUBDIR / "train_config.json").is_file():
            print(f"[train] cannot resume: no checkpoint under {run_dir}/checkpoints/last", file=sys.stderr)
            return EXIT_USAGE
        previous = load_checkpoint_trace(run_dir)
        saved = json.loads((run_dir / PRETRAINED_SUBDIR / "train_config.json").read_text())
        # A resumed run continues with the saved configuration (LeRobot reads it from the
        # checkpoint), so the arguments that change the computation must agree with it.
        mismatch = resume_mismatches(saved, steps=args.steps, device=device, seed=args.seed, batch_size=batch_size)
        fast_mismatch = fast_data_resume_mismatch(previous.get("sessions", []), args.fast_data)
        if fast_mismatch:
            mismatch.append(fast_mismatch)
        if mismatch:
            print(f"[train] cannot resume: {'; '.join(mismatch)}", file=sys.stderr)
            return EXIT_USAGE
    elif run_dir.exists():
        if scratch or args.overwrite:
            shutil.rmtree(run_dir)
        else:
            print(f"[train] {run_dir} exists; pass --overwrite to replace it (or --resume)", file=sys.stderr)
            return EXIT_USAGE
    run_dir.parent.mkdir(parents=True, exist_ok=True)

    lerobot_args = build_lerobot_args(
        policy_args, dataset_root, split.train, run_dir, run_name, args.steps, batch_size, args.seed,
        device=device, save_every=args.save_every, num_workers=args.num_workers,
    )
    if args.resume:
        # LeRobot's own resume: the config comes from the checkpoint; step, RNG states (python,
        # numpy, torch, cuda), optimizer and LR scheduler are restored, and the sampler order is
        # a function of (seed, epoch) with the offset derived from the step.
        lerobot_args = [f"--config_path={(run_dir / PRETRAINED_SUBDIR / 'train_config.json').as_posix()}",
                        "--resume=true"]
    print(f"[train] run={run_name} device={device} threads={args.threads} batch={batch_size} steps={args.steps}"
          f"{' (resume)' if args.resume else ''}", flush=True)
    print(f"[train] split: {len(split.train)} train / {len(split.held_out)} held-out episodes ({split.source})")
    print("[train] lerobot-train " + " ".join(a if len(a) < 200 else a[:200] + "...]" for a in lerobot_args), flush=True)

    session = {"resumed": bool(args.resume), "device": device, "fast_data": bool(args.fast_data)}
    try:
        trace = run_lerobot_training(lerobot_args, allow_degenerate_stats=args.allow_degenerate_stats,
                                     previous=previous, stop_after=args.stop_after, session=session,
                                     fast_data=args.fast_data)
    except StopTraining as exc:
        print(f"[train] {exc}; checkpoints in {run_dir}/checkpoints, resume with --resume", flush=True)
        return 0
    train_end = time.perf_counter()
    sps, warmup = steps_per_second(trace.step_end)
    history = load_checkpoint_trace(run_dir)  # whole loss history, all sessions
    if len(history["loss"]) != args.steps:
        raise RuntimeError(f"loss history has {len(history['loss'])} steps, expected {args.steps}")
    loss, loss_window = final_train_loss(history["loss"])

    pretrained_dir = run_dir / PRETRAINED_SUBDIR
    val_loss: float | None = None
    n_val_frames = 0
    if not args.skip_val:
        val_loss, n_val_frames = compute_val_loss(
            pretrained_dir, dataset_root, split.held_out, batch_size, args.seed, device=device
        )

    import lerobot

    train_config = json.loads((pretrained_dir / "train_config.json").read_text())
    loop_s = (trace.step_end[-1] - trace.loop_start) if trace.loop_start is not None else None
    metrics: dict[str, Any] = {
        # docs/PROTOCOL.md §6 keys
        "run": run_name,
        "policy": args.policy,
        "obs": args.obs,
        "seed": args.seed,
        "steps": len(history["loss"]),
        "wall_s": time.perf_counter() - wall_start,
        "final_train_loss": loss,
        "val_loss": val_loss,
        "framework": f"lerobot-{lerobot.__version__}",
        # Additional provenance
        **environment_info(device),
        "n_resumes": int(history.get("n_resumes", 0)),
        "sessions": history.get("sessions", []),
        "steps_this_session": len(trace.step_end),
        "save_every": args.save_every,
        "num_workers": args.num_workers,
        "fast_data": bool(args.fast_data),
        # The proof that the fast path returns LeRobot's items exactly (docs/PROTOCOL.md §10.27).
        "fast_data_proof": FAST_DATA_PROOF.as_posix() if args.fast_data else None,
        "fast_data_info": _fast_data_info() if args.fast_data else None,
        # CUDA: the settings requested before training and read back after it. CPU: read back only
        # (CPU kernels used here are deterministic; the resume proof checks bit-identity on CPU).
        "determinism": {"requested": determinism, "after_training": read_back_determinism()},
        "train_wall_s_all_sessions": float(sum(s.get("wall_s", 0.0) for s in history.get("sessions", []))),
        "final_train_loss_window_steps": loss_window,
        "final_train_loss_terms": final_loss_terms(history["terms"]),
        "last_step_train_loss": history["loss"][-1],
        "steps_per_s": sps,
        "steps_per_s_warmup_skipped": warmup,
        "train_loop_s": loop_s,
        "startup_s": (trace.loop_start - wall_start) if trace.loop_start is not None else None,
        "post_train_s": time.perf_counter() - train_end,
        "threads": args.threads,
        "torch_num_threads": torch.get_num_threads(),
        "batch_size": batch_size,
        "dataset_root": dataset_root.as_posix(),
        "dataset_folder_check": folder_check,
        "n_train_episodes": len(split.train),
        "n_held_out_episodes": len(split.held_out),
        "n_held_out_frames": n_val_frames,
        "split_source": split.source,
        "degenerate_stat_channels": degenerate,
        "masked_stat_channels": find_masked_channels(stats),
        "smallest_input_std": {key: {"channel": i, "std": v} for key, (i, v) in smallest_std(stats).items()},
        "config_hash": config_hash(train_config),
        "policy_cli_args": policy_args,
    }
    metrics["wall_s"] = time.perf_counter() - wall_start
    (run_dir / METRICS_FILENAME).write_text(json.dumps(metrics, indent=2) + "\n")
    if not scratch:
        RESULTS_TRAIN_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_TRAIN_DIR / f"{run_name}.json").write_text(json.dumps(metrics, indent=2) + "\n")

    sps_text = f"{sps:.3f}" if sps is not None else "n/a"
    val_text = f"{val_loss:.6f}" if val_loss is not None else "null"
    print(
        f"[train] done run={run_name} steps={metrics['steps']} steps_per_s={sps_text} "
        f"wall_s={metrics['wall_s']:.1f} final_train_loss={loss:.6f} val_loss={val_text} "
        f"config_hash={metrics['config_hash']} metrics={(run_dir / METRICS_FILENAME).as_posix()}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
