"""Convert raw expert episodes into the touch and no-touch datasets (docs/PROTOCOL.md §5).

    python -m data.build_datasets                      # data/raw -> data/lerobot/tactile_{touch,notouch}
    python -m data.build_datasets --raw_dir DIR --out_root DIR   # dry run somewhere else

Both variants are written from the same list of successful episodes, in the same order, with the
same 90/10 split by episode (seed 0). After writing, both variants are read back from disk and
compared, the normalisation statistics are checked, and a manifest is written.

The dataset ``action`` is the raw ``action_clean`` array (the expert's intended action, docs/PROTOCOL.md
§10.25); ``action_executed`` is only replayed by ``--audit_env``. Only the arrays listed in
``data.schema.RAW_ARRAY_DIMS`` are read from a raw file. A raw file may
carry ``true_hole_xy`` for auditing; it is used by the leak check only and never stored.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from data import normalisation, schema

LOG =logging.getLogger("data.build_datasets")

DEFAULT_RAW_DIR = "data/raw"
DEFAULT_OUT_ROOT = {"lerobot": "data/lerobot", "npz": "data/npz"}
DEFAULT_PREFIX = {"lerobot": "tactile_", "npz": ""}
DEFAULT_MANIFEST = "data/manifest.json"
FORMAT_LABEL = {"lerobot": "lerobot", "npz": "npz_fallback"}
LEAK_TOL_M = 1e-7
HOLE_NOMINAL_XY = (0.50, 0.00)  # docs/PROTOCOL.md §1, fixed task geometry


# --------------------------------------------------------------------------------------------
# Raw episodes
# --------------------------------------------------------------------------------------------
@dataclass
class RawEpisode:
    file: str
    seed: int
    sigma_mm: float
    steps: int
    success: bool
    arrays: dict[str, np.ndarray]
    synthetic: bool = False
    truncated_final_obs: bool = False
    # Audit only. Never passed to the dataset writers.
    true_hole_xy: np.ndarray | None = field(default=None, repr=False)


def load_raw_episode(path: Path) -> tuple[RawEpisode | None, str | None]:
    """Read and validate one raw episode. Returns (episode, None) or (None, reason)."""
    try:
        with np.load(path, allow_pickle=False) as npz:
            keys = set(npz.files)
            missing = [k for k in (*schema.RAW_ARRAY_DIMS, *schema.RAW_SCALARS) if k not in keys]
            if missing and schema.LEGACY_RAW_ACTION_KEY in keys and not (set(schema.RAW_ACTION_KEYS) & keys):
                return None, ("legacy raw episode: a single executed 'action' array and no 'action_clean' "
                              "(recorded before docs/PROTOCOL.md §10.25); regenerate it with expert.generate")
            if missing:
                return None, f"missing keys {missing}"
            arrays = {k: np.asarray(npz[k]) for k in schema.RAW_ARRAY_DIMS}
            success = bool(np.asarray(npz["success"]).item())
            seed = int(np.asarray(npz["seed"]).item())
            sigma_mm = float(np.asarray(npz["sigma_mm"]).item())
            steps = int(np.asarray(npz["steps"]).item())
            synthetic = bool(np.asarray(npz["synthetic"]).item()) if "synthetic" in keys else False
            truth = np.asarray(npz["true_hole_xy"], dtype=np.float64).reshape(-1) if "true_hole_xy" in keys else None
    except Exception as exc:  # noqa: BLE001 - a corrupt file is a rejected episode, not a crash
        return None, f"unreadable: {exc!r}"

    clean = arrays[schema.RAW_CLEAN_ACTION_KEY]
    n = int(clean.shape[0]) if clean.ndim == 2 else -1
    if n < 1:
        return None, f"{schema.RAW_CLEAN_ACTION_KEY} has shape {clean.shape}"
    truncated = False
    for key, dim in schema.RAW_ARRAY_DIMS.items():
        arr = arrays[key]
        if arr.ndim != 2 or arr.shape[1] != dim:
            return None, f"{key} has shape {arr.shape}, expected (T, {dim})"
        if arr.shape[0] == n + 1 and key not in schema.RAW_ACTION_KEYS:
            arr = arr[:n]  # a trailing final observation has no action; drop it
            truncated = True
        if arr.shape[0] != n:
            return None, f"{key} has {arr.shape[0]} rows, {schema.RAW_CLEAN_ACTION_KEY} has {n}"
        if not np.all(np.isfinite(arr)):
            return None, f"{key} contains non-finite values"
        arrays[key] = arr.astype(np.float32, copy=False)
    if truth is not None and truth.shape != (2,):
        return None, f"true_hole_xy has shape {truth.shape}"
    return (
        RawEpisode(
            file=path.name, seed=seed, sigma_mm=sigma_mm, steps=n, success=success, arrays=arrays,
            synthetic=synthetic, truncated_final_obs=truncated or steps != n, true_hole_xy=truth,
        ),
        None,
    )


def load_raw_dir(raw_dir: Path, sigma_mm: float | None = None) -> tuple[list[RawEpisode], dict]:
    """Load every ``*.npz`` in ``raw_dir`` (sorted by file name) and return the successful, valid ones."""
    files = sorted(p for p in raw_dir.glob("*.npz") if p.is_file())
    used: list[RawEpisode] = []
    failed: list[RawEpisode] = []
    rejected: list[dict] = []
    n_success = n_failed = n_other_sigma = 0
    sigma_counts: dict[str, int] = {}
    for path in files:
        ep, reason = load_raw_episode(path)
        if ep is None:
            rejected.append({"file": path.name, "reason": reason})
            continue
        sigma_counts[f"{ep.sigma_mm:g}"] = sigma_counts.get(f"{ep.sigma_mm:g}", 0) + 1
        if sigma_mm is not None and abs(ep.sigma_mm - sigma_mm) > 1e-9:
            n_other_sigma += 1
            continue
        if not ep.success:
            n_failed += 1
            failed.append(ep)
            continue
        n_success += 1
        used.append(ep)
    counts = {
        "generated": len(files),
        "successful": n_success,
        "used": len(used),
        "expert_failures_filtered": n_failed,
        "rejected_invalid": len(rejected),
        "excluded_other_sigma": n_other_sigma,
        "sigma_mm_counts": sigma_counts,
        "rejected": rejected,
        "saturation_expert_failures": saturation_report(failed),
    }
    LOG.info(
        "raw episodes in %s: generated=%d successful=%d used=%d expert_failures=%d invalid=%d other_sigma=%d",
        raw_dir, counts["generated"], n_success, len(used), n_failed, len(rejected), n_other_sigma,
    )
    for item in rejected:
        LOG.warning("rejected %s: %s", item["file"], item["reason"])
    return used, counts


# --------------------------------------------------------------------------------------------
# Split and hashes
# --------------------------------------------------------------------------------------------
def split_episodes(n_episodes: int, seed: int = 0, val_fraction: float = 0.1) -> tuple[list[int], list[int]]:
    """Split episode indices 0..n-1 into (train, val) by episode. Deterministic in ``seed``."""
    if n_episodes < 2:
        return list(range(n_episodes)), []
    perm = np.random.default_rng(seed).permutation(n_episodes)
    n_val = min(n_episodes - 1, max(1, int(round(n_episodes * val_fraction))))
    val = sorted(int(i) for i in perm[:n_val])
    train = sorted(int(i) for i in perm[n_val:])
    return train, val


def _sha256_json(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def episode_list_hash(episodes: list[RawEpisode]) -> str:
    """Hash of the ordered episode list: (dataset episode index, raw file, seed, frames)."""
    return _sha256_json([[i, ep.file, ep.seed, ep.steps] for i, ep in enumerate(episodes)])


def layout_hash(episode_index: np.ndarray) -> tuple[str, list[int]]:
    """Hash of (episode index, frame count) pairs as found in a written dataset."""
    ids, counts = np.unique(np.asarray(episode_index), return_counts=True)
    lengths = [int(c) for c in counts]
    return _sha256_json([[int(i), int(c)] for i, c in zip(ids, counts)]), lengths


def shared_content_hash(state: np.ndarray, hole_estimate: np.ndarray, action: np.ndarray) -> str:
    """Hash of the values both variants must share exactly: state, hole estimate and action."""
    digest = hashlib.sha256()
    for arr in (state, hole_estimate, action):
        digest.update(np.ascontiguousarray(arr, dtype="<f4").tobytes())
    return digest.hexdigest()


def folder_sha256(root: str | Path) -> str:
    """Hash of every file in a dataset folder (relative path and bytes), in sorted path order."""
    root = Path(root)
    digest = hashlib.sha256()
    for path in sorted((p for p in root.rglob("*") if p.is_file()), key=lambda p: p.relative_to(root).as_posix()):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def folder_matches_manifest(root: str | Path, manifest_path: str | Path = DEFAULT_MANIFEST) -> tuple[bool, str]:
    """Check that a dataset folder is byte-for-byte the one the manifest describes.

    Returns (ok, reason). A training run should refuse a folder that does not match, because the
    split and the statistics in the manifest were computed for exactly those files.
    """
    root = Path(root)
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        return False, f"no manifest at {manifest_path}"
    manifest = json.loads(manifest_path.read_text())
    for variant in manifest.get("datasets", {}).values():
        if Path(variant["root"]).resolve() == root.resolve() or Path(variant["root"]).name == root.name:
            expected = variant.get("folder_sha256")
            actual = folder_sha256(root)
            if expected == actual:
                return True, "folder hash matches the manifest"
            return False, f"folder hash {actual[:12]} differs from the manifest's {str(expected)[:12]}"
    return False, f"{root} is not listed in {manifest_path}"


# Sensor saturation limits (docs/PROTOCOL.md §10.16); read from sim/constants.py when defined there.
SATURATION_LIMITS_CONTRACT = {"TAXEL_RANGE_N": 70.0, "WRIST_FORCE_RANGE_N": 150.0, "WRIST_TORQUE_RANGE_NM": 15.0}


def saturation_limits() -> tuple[dict[str, float], str]:
    try:
        from sim import constants as sim_constants

        found = {k: float(getattr(sim_constants, k)) for k in SATURATION_LIMITS_CONTRACT if hasattr(sim_constants, k)}
    except Exception:  # noqa: BLE001 - the simulator package is optional for this report
        found = {}
    source = "sim/constants.py" if len(found) == len(SATURATION_LIMITS_CONTRACT) else (
        "docs/PROTOCOL.md §10.16 (not all limits are defined in sim/constants.py)")
    return {**SATURATION_LIMITS_CONTRACT, **found}, source


def saturation_report(episodes: list[RawEpisode]) -> dict:
    """Count episodes and frames whose sensor readings sit at (or beyond) the §10.16 limits."""
    limits, source = saturation_limits()
    groups = {
        "taxels": ("touch_taxels", slice(0, 18), limits["TAXEL_RANGE_N"]),
        "wrist_force": ("wrist_ft", slice(0, 3), limits["WRIST_FORCE_RANGE_N"]),
        "wrist_torque": ("wrist_ft", slice(3, 6), limits["WRIST_TORQUE_RANGE_NM"]),
    }
    report: dict = {"limits_source": source, "n_episodes": len(episodes), "groups": {}}
    hit_any: set[int] = set()
    for name, (key, cols, limit) in groups.items():
        hit, frames, beyond, peak = [], 0, 0, 0.0
        for i, ep in enumerate(episodes):
            mag = np.abs(np.asarray(ep.arrays[key], dtype=np.float64)[:, cols])
            at_limit = (mag >= limit * (1.0 - 1e-6)).any(axis=1)
            if at_limit.any():
                hit.append(i)
                frames += int(at_limit.sum())
            beyond += int((mag > limit * (1.0 + 1e-6)).sum())
            peak = max(peak, float(mag.max()) if mag.size else 0.0)
        report["groups"][name] = {"limit": limit, "episodes_at_limit": len(hit), "frames_at_limit": frames,
                                  "values_beyond_limit": beyond, "max_abs": peak}
        hit_any.update(hit)
    report["episodes_at_limit"] = len(hit_any)
    report["episode_indices_at_limit"] = sorted(hit_any)[:100]
    report["note"] = ("episode indices refer to the list counted here; values beyond the limit mean the "
                      "recording was made without the environment's clipping")
    return report


# --------------------------------------------------------------------------------------------
# LeRobot backend
# --------------------------------------------------------------------------------------------
def lerobot_version() -> str | None:
    try:
        import lerobot

        return str(lerobot.__version__)
    except Exception:  # noqa: BLE001
        return None


def _import_lerobot_dataset():
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        raise RuntimeError(
            "The LeRobot dataset API is not importable in this environment "
            f"({exc}). Install the 'lerobot[dataset]' extra, or pass --format npz to write the "
            "documented fallback format (docs/PROTOCOL.md §5)."
        ) from exc
    return LeRobotDataset


def write_lerobot(root: Path, repo_id: str, episodes: list[RawEpisode], obs_mode: str) -> None:
    LeRobotDataset = _import_lerobot_dataset()
    try:  # one progress bar per episode is noise in the build log
        import datasets as hf_datasets

        hf_datasets.disable_progress_bars()
    except Exception:  # noqa: BLE001
        pass
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=schema.FPS,
        features=schema.feature_spec(obs_mode),
        root=root,
        robot_type="franka_panda",
        use_videos=False,
    )
    try:
        for ep in episodes:
            feats = schema.episode_features(ep.arrays, obs_mode)
            for t in range(ep.steps):
                frame = {key: feats[key][t] for key in schema.FEATURE_KEYS}
                frame["task"] = schema.TASK
                dataset.add_frame(frame)
            dataset.save_episode()
    finally:
        dataset.finalize()


def read_lerobot_columns(root: Path) -> dict[str, np.ndarray]:
    """Read the written parquet files directly (independent of the dataset class)."""
    import pandas as pd

    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files under {root / 'data'}")
    frame = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True).sort_values("index")
    out: dict[str, np.ndarray] = {}
    for key in schema.FEATURE_KEYS:
        out[key] = np.stack([np.asarray(v, dtype=np.float32) for v in frame[key].to_numpy()])
    for key in ("episode_index", "frame_index", "index", "timestamp"):
        out[key] = frame[key].to_numpy()
    return out


def load_check_lerobot(root: Path, repo_id: str, train_ids: list[int], batch_size: int = 32) -> dict:
    """Load with the dataset class and a torch DataLoader; return shapes, dtypes and counts."""
    import torch

    LeRobotDataset = _import_lerobot_dataset()
    dataset = LeRobotDataset(repo_id, root=root)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    batch = next(iter(loader))
    out = {
        "n_frames": int(len(dataset)),
        "n_episodes": int(dataset.meta.total_episodes),
        "fps": int(dataset.meta.fps),
        "batch_shapes": {k: list(batch[k].shape) for k in schema.FEATURE_KEYS},
        "batch_dtypes": {k: str(batch[k].dtype) for k in schema.FEATURE_KEYS},
        "batch_keys": sorted(batch.keys()),
        "task": batch["task"][0] if "task" in batch else None,
    }
    # The statistics a training run receives when only the training episodes are selected must be
    # the ones in meta/stats.json (not statistics re-aggregated from the selected episodes).
    train_view = LeRobotDataset(repo_id, root=root, episodes=train_ids) if train_ids else dataset
    out["n_train_frames_via_episodes_arg"] = int(len(train_view))
    out["stats_equal_stats_file"] = _stats_equal_file(train_view.meta.stats, root)
    return out


def _stats_equal_file(loaded: dict, root: Path) -> bool:
    on_disk = json.loads((root / "meta" / "stats.json").read_text())
    for key in schema.FEATURE_KEYS:
        for name in normalisation.MASK_VALUES:
            a = np.asarray(loaded[key][name], dtype=np.float64).reshape(-1)
            b = np.asarray(on_disk[key][name], dtype=np.float64).reshape(-1)
            if a.shape != b.shape or not np.allclose(a, b, rtol=1e-6, atol=0.0):
                return False
    return True


# --------------------------------------------------------------------------------------------
# npz fallback backend (docs/PROTOCOL.md §5)
# --------------------------------------------------------------------------------------------
def compute_stats(columns: dict[str, np.ndarray]) -> dict[str, dict[str, list[float]]]:
    stats: dict[str, dict[str, list[float]]] = {}
    for key in schema.FEATURE_KEYS:
        arr = np.asarray(columns[key], dtype=np.float64)
        stats[key] = {
            "mean": arr.mean(axis=0).tolist(),
            "std": arr.std(axis=0).tolist(),
            "min": arr.min(axis=0).tolist(),
            "max": arr.max(axis=0).tolist(),
            "count": [int(arr.shape[0])],
        }
    return stats


def write_npz(root: Path, repo_id: str, episodes: list[RawEpisode], obs_mode: str) -> None:
    (root / "episodes").mkdir(parents=True)
    (root / "meta").mkdir()
    index0 = 0
    meta_eps = []
    cols: dict[str, list[np.ndarray]] = {k: [] for k in schema.FEATURE_KEYS}
    for i, ep in enumerate(episodes):
        feats = schema.episode_features(ep.arrays, obs_mode)
        n = ep.steps
        np.savez(
            root / "episodes" / f"episode_{i:06d}.npz",
            **feats,
            episode_index=np.full(n, i, dtype=np.int64),
            frame_index=np.arange(n, dtype=np.int64),
            index=np.arange(index0, index0 + n, dtype=np.int64),
            timestamp=(np.arange(n, dtype=np.float64) / schema.FPS).astype(np.float32),
        )
        meta_eps.append({"episode_index": i, "length": n, "dataset_from_index": index0, "dataset_to_index": index0 + n})
        index0 += n
        for k in schema.FEATURE_KEYS:
            cols[k].append(feats[k])
    info = {
        "format": "npz_fallback",
        "repo_id": repo_id,
        "fps": schema.FPS,
        "task": schema.TASK,
        "obs_mode": obs_mode,
        "total_episodes": len(episodes),
        "total_frames": index0,
        "features": {k: {**v, "shape": list(v["shape"])} for k, v in schema.feature_spec(obs_mode).items()},
    }
    (root / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    (root / "meta" / "episodes.json").write_text(json.dumps(meta_eps, indent=1))
    stats = compute_stats({k: np.concatenate(v) for k, v in cols.items()})
    (root / "meta" / "stats.json").write_text(json.dumps(stats, indent=1))


def read_npz_columns(root: Path) -> dict[str, np.ndarray]:
    files = sorted((root / "episodes").glob("episode_*.npz"))
    if not files:
        raise FileNotFoundError(f"no episode files under {root / 'episodes'}")
    parts: dict[str, list[np.ndarray]] = {}
    for path in files:
        with np.load(path, allow_pickle=False) as npz:
            for key in npz.files:
                parts.setdefault(key, []).append(np.asarray(npz[key]))
    return {k: np.concatenate(v) for k, v in parts.items()}


def load_check_npz(root: Path, repo_id: str, train_ids: list[int], batch_size: int = 32) -> dict:
    import torch

    from data.npz_dataset import NpzEpisodeDataset

    dataset = NpzEpisodeDataset(root)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    batch = next(iter(loader))
    out = {
        "n_frames": int(len(dataset)),
        "n_episodes": int(dataset.num_episodes),
        "fps": int(dataset.fps),
        "batch_shapes": {k: list(batch[k].shape) for k in schema.FEATURE_KEYS},
        "batch_dtypes": {k: str(batch[k].dtype) for k in schema.FEATURE_KEYS},
        "batch_keys": sorted(batch.keys()),
        "task": batch["task"][0] if "task" in batch else None,
    }
    train_view = NpzEpisodeDataset(root, episodes=train_ids) if train_ids else dataset
    out["n_train_frames_via_episodes_arg"] = int(len(train_view))
    out["stats_equal_stats_file"] = _stats_equal_file(train_view.stats, root)
    return out


BACKENDS = {
    "lerobot": (write_lerobot, read_lerobot_columns, load_check_lerobot),
    "npz": (write_npz, read_npz_columns, load_check_npz),
}


# --------------------------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------------------------
def apply_stats(root: Path, masked: dict, measured: dict) -> None:
    """Write the docs/PROTOCOL.md §10.10 statistics into ``meta/stats.json`` (same path for every format).

    Entries of other columns already in the file (indices, timestamps) are kept. The measured,
    unmasked training-split statistics are kept next to it for auditing.
    """
    path = root / "meta" / "stats.json"
    stats = json.loads(path.read_text()) if path.exists() else {}
    for key in schema.FEATURE_KEYS:
        stats[key] = masked[key]
    path.write_text(json.dumps(stats, indent=4))
    (root / "meta" / "stats_measured_train.json").write_text(json.dumps(measured, indent=4))


def check_stats(stats: dict, train_columns: dict[str, np.ndarray], obs_mode: str, masked_channels: dict) -> dict:
    """Check the stored statistics against the frames they should describe.

    Active channels must equal statistics recomputed here from the training-split frames read
    back from disk; masked channels must hold the mask values; nothing may be non-finite and
    no channel may be left with a standard deviation below the inactive threshold.
    """
    spec = schema.feature_spec(obs_mode)
    recomputed = normalisation.measure_stats(train_columns)
    taxels = normalisation.taxel_indices(obs_mode)
    report: dict = {"ok": True, "problems": [], "masked_channel_names": {}, "max_abs_diff_active_vs_recomputed": {},
                    "min_std": {}}

    def fail(message: str) -> None:
        report["ok"] = False
        report["problems"].append(message)

    for key in schema.FEATURE_KEYS:
        entry = stats.get(key)
        names = list(normalisation.MASK_VALUES)
        if entry is None or not all(name in entry for name in names):
            fail(f"{key}: statistics missing")
            continue
        dim = spec[key]["shape"][0]
        masked = sorted(masked_channels.get(key, []))
        active = [j for j in range(dim) if j not in masked]
        report["masked_channel_names"][key] = [spec[key]["names"][j] for j in masked]
        # The masked set must be exactly what the rule gives on the frames read back from disk,
        # and no protected channel may be masked.
        expected_masked = normalisation.masked_set(key, recomputed[key]["std"], taxels.get(key, ()))
        if expected_masked != masked:
            fail(f"{key}: masked channels {masked} differ from the rule applied to the training frames {expected_masked}")
        protected_masked = sorted(set(masked) & set(normalisation.PROTECTED_CHANNELS.get(key, ())))
        if protected_masked:
            fail(f"{key}: protected channel(s) {protected_masked} are masked")
        worst = 0.0
        for name in names:
            value = np.asarray(entry[name], dtype=np.float64).reshape(-1)
            if value.shape != (dim,):
                fail(f"{key}.{name}: shape {value.shape}, expected ({dim},)")
                continue
            if not np.all(np.isfinite(value)):
                fail(f"{key}.{name}: non-finite values")
            if masked and not np.all(value[masked] == normalisation.MASK_VALUES[name]):
                fail(f"{key}.{name}: masked channels do not hold the mask value")
            if active:
                worst = max(worst, float(np.max(np.abs(value[active] - np.asarray(recomputed[key][name])[active]))))
        report["max_abs_diff_active_vs_recomputed"][key] = worst
        if worst > 1e-9:
            fail(f"{key}: active-channel statistics differ from the training-split frames by {worst:.3g}")
        std = np.asarray(entry["std"], dtype=np.float64).reshape(-1)
        report["min_std"][key] = float(std.min())
        if std.min() < normalisation.INACTIVE_STD:
            fail(f"{key}: a channel is left with std {std.min():.3g}")
        if int(np.asarray(entry["count"]).reshape(-1)[0]) != int(train_columns[key].shape[0]):
            fail(f"{key}: count is not the number of training-split frames")
    return report


LEAK_REGRESSION_FRAMES = (0, 1, 2, 3)
LEAK_REGRESSION_RATIO = 0.5
# With n episodes, a column unrelated to the truth passes the 0.5 ratio by chance with probability
# P(F(1, n-4) > 3 (n-4)): about 1e-3 per test at n = 12 (too many false alarms over ~260 tests),
# 3e-6 at n = 20, 3e-9 at n = 30.
LEAK_REGRESSION_MIN_EPISODES = 20


def regression_leak_check(episodes: list[RawEpisode], columns: dict[str, np.ndarray]) -> dict:
    """Find scaled, offset or sign-flipped copies of the true hole position (any affine function).

    Over episodes, the true x (and y) is regressed by least squares on [1, estimate_x, estimate_y]
    and on [1, estimate_x, estimate_y, c], for every column c of every feature at each of the first
    frames. A column that carries the truth in any unit or with any offset removes most of the
    estimate-only residual; it is flagged when the residual falls below ``LEAK_REGRESSION_RATIO``
    of the estimate-only residual. Only early frames are tested: before contact nothing but the
    noisy estimate depends on the hole position, while later frames legitimately carry it (the
    peg ends up in the hole).
    """
    ep_index = np.asarray(columns["episode_index"])
    known = [i for i, ep in enumerate(episodes) if ep.true_hole_xy is not None]
    rows = {i: np.flatnonzero(ep_index == i) for i in known}
    usable = [i for i in known if rows[i].size > max(LEAK_REGRESSION_FRAMES)]
    out: dict = {"evaluated": False, "frames": list(LEAK_REGRESSION_FRAMES), "ratio_limit": LEAK_REGRESSION_RATIO,
                 "n_episodes": len(usable), "flagged": []}
    if len(usable) < LEAK_REGRESSION_MIN_EPISODES:
        out["reason"] = f"fewer than {LEAK_REGRESSION_MIN_EPISODES} episodes with a known truth"
        return out
    truth = np.stack([episodes[i].true_hole_xy for i in usable]).astype(np.float64)
    env = np.asarray(columns[schema.ENV_STATE_KEY], dtype=np.float64)
    estimate = np.stack([env[rows[i][0], :2] for i in usable])

    def standardise(x: np.ndarray) -> np.ndarray:
        sd = x.std(axis=0)
        return (x - x.mean(axis=0)) / np.where(sd > 0, sd, 1.0)

    def rms_residual(design: np.ndarray) -> np.ndarray:
        coef, *_ = np.linalg.lstsq(design, truth, rcond=None)
        return np.sqrt(np.mean((truth - design @ coef) ** 2, axis=0))

    base = np.hstack([np.ones((len(usable), 1)), standardise(estimate)])
    r0 = rms_residual(base)
    out["estimate_only_residual_mm"] = (r0 * 1e3).tolist()
    worst = {"ratio": float("inf")}
    for key in schema.FEATURE_KEYS:
        arr = np.asarray(columns[key], dtype=np.float64)
        for t in LEAK_REGRESSION_FRAMES:
            values = np.stack([arr[rows[i][t]] for i in usable])
            for j in range(values.shape[1]):
                c = values[:, j]
                sd = float(c.std())
                if not np.isfinite(sd) or sd <= 1e-12 * (float(np.abs(c).max()) + 1e-300):
                    continue  # constant over episodes: carries no information
                ratio = rms_residual(np.hstack([base, ((c - c.mean()) / sd)[:, None]])) / np.maximum(r0, 1e-12)
                for axis in (0, 1):
                    if ratio[axis] < worst["ratio"]:
                        worst = {"ratio": float(ratio[axis]), "feature": key, "column": j, "frame": t, "axis": "xy"[axis]}
                    if ratio[axis] < LEAK_REGRESSION_RATIO:
                        out["flagged"].append({"feature": key, "columns": [j], "frame": t, "axis": "xy"[axis],
                                               "residual_ratio": float(ratio[axis]), "form": "affine (regression)"})
    out["evaluated"] = True
    out["smallest_residual_ratio"] = worst
    return out


def leak_check(episodes: list[RawEpisode], columns: dict[str, np.ndarray], tol_m: float = LEAK_TOL_M) -> dict:
    """Look for the true hole position in every pair of adjacent columns of every feature.

    A pair of columns counts as a leak for an episode when it equals that episode's true hole xy
    (within ``tol_m``) on any frame. Episodes whose raw file has no ``true_hole_xy`` cannot be
    checked numerically and are counted separately.
    """
    ep_index = np.asarray(columns["episode_index"])
    leaks: list[dict] = []
    n_checked = 0
    min_gap = float("inf")
    nominal = np.asarray(HOLE_NOMINAL_XY, dtype=np.float64)
    est_errors: list[np.ndarray] = []
    sigmas: set[float] = set()
    column_hits: dict[tuple, list[int]] = {}
    for i, ep in enumerate(episodes):
        if ep.true_hole_xy is None:
            continue
        n_checked += 1
        rows = ep_index == i
        truth = ep.true_hole_xy.astype(np.float64)
        for key in schema.FEATURE_KEYS:
            arr = np.asarray(columns[key], dtype=np.float64)[rows]
            for j in range(arr.shape[1] - 1):
                gap = np.max(np.abs(arr[:, j : j + 2] - truth), axis=1)  # per frame
                best = float(gap.min())
                min_gap = min(min_gap, best)
                if best <= tol_m:
                    leaks.append({"episode_index": i, "feature": key, "columns": [j, j + 1], "gap_m": best})
            # Single columns: a column that holds one coordinate of the truth for at least half
            # of the episode, in metres or millimetres, absolute or relative to the nominal
            # hole position. Catches swapped, non-adjacent and single-axis copies.
            for form, (value, scale) in {
                "m": (truth, 1.0), "mm": (truth * 1e3, 1e3),
                "offset_m": (truth - nominal, 1.0), "offset_mm": ((truth - nominal) * 1e3, 1e3),
            }.items():
                for j in range(arr.shape[1]):
                    if form.startswith("offset") and not np.any(arr[:, j]):
                        continue  # an all-zero column carries no information
                    for axis in (0, 1):
                        frac = float(np.mean(np.abs(arr[:, j] - value[axis]) <= tol_m * scale))
                        if frac >= 0.5:
                            column_hits.setdefault((key, j, form, "xy"[axis]), []).append(i)
        est_errors.append(np.asarray(columns[schema.ENV_STATE_KEY], dtype=np.float64)[rows][0, :2] - truth)
        sigmas.add(float(ep.sigma_mm))

    # One episode can match by chance (the noise draw of the estimate lands within the tolerance
    # with probability of about 4e-5 per axis), a copied column matches in every episode.
    for (key, j, form, axis), hit_episodes in column_hits.items():
        if len(hit_episodes) >= min(2, n_checked):
            leaks.append({"feature": key, "columns": [j], "form": form, "axis": axis,
                          "n_episodes": len(hit_episodes), "episode_index": hit_episodes[0]})

    # Scaled and offset copies (any affine function of the truth) on the early frames.
    regression = regression_leak_check(episodes, columns)
    leaks.extend(regression["flagged"])

    # The stored estimate must be the noisy one: its error against the truth, over episodes,
    # should have about the nominal standard deviation. Evaluated only with enough episodes.
    noise: dict = {"evaluated": False}
    if n_checked >= 20 and len(sigmas) == 1:
        std_mm = (np.std(np.asarray(est_errors), axis=0, ddof=1) * 1e3).tolist()
        sigma = sigmas.pop()
        noise = {"evaluated": True, "sigma_mm": sigma, "estimate_error_std_mm": std_mm,
                 "accepted_range_mm": [0.5 * sigma, 1.5 * sigma],
                 "plausible": bool(all(0.5 * sigma <= s <= 1.5 * sigma for s in std_mm))}
    return {
        "episodes_with_truth_checked": n_checked,
        "episodes_without_truth": len(episodes) - n_checked,
        "n_leaks": len(leaks),
        "leaks": leaks[:20],
        "min_gap_to_truth_m": None if n_checked == 0 else min_gap,
        "tolerance_m": tol_m,
        "feature_keys_written": list(schema.FEATURE_KEYS),
        "scope": "exact copies of the true hole xy: adjacent column pairs (any frame); single columns holding "
                 "x or y for at least half an episode in two or more episodes, in m or mm, absolute or relative "
                 "to the nominal position; any affine function of x or y (scaled, offset, sign-flipped) in any "
                 "single column on frames 0-3, by regression over episodes; the estimate's error against the "
                 "truth must have about the nominal standard deviation. "
                 "Non-linear functions, and copies that appear only after frame 3, are not detected.",
        "regression": regression,
        "estimate_noise": noise,
        "passed": len(leaks) == 0,
        "numeric_check_done": n_checked > 0,
    }


def verify_variant(
    backend: str, root: Path, repo_id: str, obs_mode: str, episodes: list[RawEpisode], train_ids: list[int],
    masked_channels: dict,
) -> dict:
    """Read one written variant back from disk and compare it with the source episodes."""
    _, read_columns, load_check = BACKENDS[backend]
    columns = read_columns(root)
    train_rows = np.isin(np.asarray(columns["episode_index"]), train_ids)
    train_columns = {k: columns[k][train_rows] for k in schema.FEATURE_KEYS}
    env = columns[schema.ENV_STATE_KEY]
    lay_hash, lengths = layout_hash(columns["episode_index"])
    expected = {k: np.concatenate([schema.episode_features(ep.arrays, obs_mode)[k] for ep in episodes])
                for k in schema.FEATURE_KEYS}
    exact = {k: bool(columns[k].shape == expected[k].shape and np.array_equal(columns[k], expected[k]))
             for k in schema.FEATURE_KEYS}
    stats = json.loads((root / "meta" / "stats.json").read_text())
    report = {
        "root": root.as_posix(),
        "repo_id": repo_id,
        "obs_mode": obs_mode,
        "feature_shapes": {k: list(columns[k].shape[1:]) for k in schema.FEATURE_KEYS},
        "feature_dtypes": {k: str(columns[k].dtype) for k in schema.FEATURE_KEYS},
        "n_episodes": len(lengths),
        "n_frames": int(columns[schema.ACTION_KEY].shape[0]),
        "episode_lengths": lengths,
        "layout_sha256": lay_hash,
        "shared_content_sha256": shared_content_hash(columns[schema.STATE_KEY], env[:, :2], columns[schema.ACTION_KEY]),
        "roundtrip_exact": exact,
        "all_finite": bool(all(np.all(np.isfinite(columns[k])) for k in schema.FEATURE_KEYS)),
        "stats_check": check_stats(stats, train_columns, obs_mode, masked_channels),
        "leak_check": leak_check(episodes, columns),
        "load_check": load_check(root, repo_id, train_ids),
    }
    return report


# --------------------------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------------------------
def _prepare_root(root: Path, overwrite: bool) -> None:
    if root.exists():
        looks_like_dataset = (root / "meta" / "info.json").exists() or not any(root.iterdir())
        if not overwrite:
            raise FileExistsError(f"{root} already exists; pass --overwrite to rebuild it")
        if not looks_like_dataset:
            raise FileExistsError(f"{root} exists and does not look like a dataset written by this tool; not deleting")
        shutil.rmtree(root)
    root.parent.mkdir(parents=True, exist_ok=True)


def build(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    out_root: str | Path | None = None,
    name_prefix: str | None = None,
    manifest_path: str | Path | None = None,
    fmt: str = "lerobot",
    overwrite: bool = False,
    split_seed: int = 0,
    val_fraction: float = 0.1,
    sigma_mm: float | None = None,
    audit_env: bool = False,
) -> dict:
    """Build both variants, verify them and write the manifest. Returns the manifest dict.

    ``audit_env`` re-creates each episode's scene in the simulator to recover the true hole
    position for the leak check (see ``data.audit``); the value is never written to a dataset.
    """
    if fmt not in BACKENDS:
        raise ValueError(f"format must be one of {sorted(BACKENDS)}")
    raw_dir = Path(raw_dir)
    default_target = out_root is None and name_prefix is None
    out_root = Path(DEFAULT_OUT_ROOT[fmt] if out_root is None else out_root)
    name_prefix = DEFAULT_PREFIX[fmt] if name_prefix is None else name_prefix
    if manifest_path is None:
        manifest_path = DEFAULT_MANIFEST if default_target else out_root / f"{name_prefix}manifest.json"
    manifest_path = Path(manifest_path)
    if fmt == "lerobot":
        _import_lerobot_dataset()  # fail before touching the disk

    episodes, counts = load_raw_dir(raw_dir, sigma_mm=sigma_mm)
    if not episodes:
        raise RuntimeError(f"no successful, valid episodes found in {raw_dir}")
    synthetic = any(ep.synthetic for ep in episodes)
    if synthetic and not (name_prefix.startswith("_") or "_scratch" in out_root.parts):
        raise RuntimeError(
            "the raw episodes are flagged synthetic; they may only be written to dataset names that "
            "start with '_' or to an output root under runs/_scratch (docs/PROTOCOL.md §10.7-8)"
        )

    leak_audit: dict | None = None
    if audit_env:
        from data import audit

        leak_audit = audit.attach_truth_from_env(episodes)
        # docs/PROTOCOL.md §10.25: the executed (noisy) actions, not the clean labels, reproduce the
        # recorded episodes in the simulator.
        leak_audit["replay"] = audit.replay_executed(episodes)

    train_ids, val_ids = split_episodes(len(episodes), seed=split_seed, val_fraction=val_fraction)
    writer = BACKENDS[fmt][0]

    # Normalisation statistics (docs/PROTOCOL.md §10.10): measured on the training split, inactive
    # channels masked. Done before anything is written, so a flagged state or action channel
    # stops the build with nothing on disk.
    norm: dict[str, tuple[dict, dict, dict]] = {}
    for obs_mode in schema.OBS_MODES:
        train_columns = {
            key: np.concatenate([schema.episode_features(episodes[i].arrays, obs_mode)[key] for i in train_ids])
            for key in schema.FEATURE_KEYS
        }
        measured = normalisation.measure_stats(train_columns)
        masked, norm_report = normalisation.mask_inactive_stats(measured, normalisation.taxel_indices(obs_mode))
        norm[obs_mode] = (measured, masked, norm_report)

    # A manifest from an earlier build must not survive next to new dataset folders if this
    # build fails half-way.
    manifest_path.unlink(missing_ok=True)
    generated_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    saturation = saturation_report(episodes)

    variants: dict[str, dict] = {}
    for obs_mode in schema.OBS_MODES:
        name = f"{name_prefix}{obs_mode}"
        root = out_root / name
        _prepare_root(root, overwrite)
        LOG.info("writing %s (%s, %d episodes) -> %s", name, fmt, len(episodes), root)
        writer(root, f"local/{name}", episodes, obs_mode)
        measured, masked, norm_report = norm[obs_mode]
        apply_stats(root, masked, measured)
        variants[obs_mode] = verify_variant(
            fmt, root, f"local/{name}", obs_mode, episodes, train_ids, norm_report["masked_channels"]
        )
        # The split travels with the dataset folder it was computed for.
        (root / "meta" / "split.json").write_text(json.dumps({
            "seed": split_seed, "val_fraction": val_fraction, "by": "episode",
            "train_episode_ids": train_ids, "val_episode_ids": val_ids,
            "layout_sha256": variants[obs_mode]["layout_sha256"],
            "episode_list_sha256": episode_list_hash(episodes),
            "build_generated_at": generated_at,
        }, indent=2))
        # Last: a hash of every file in the folder, recorded in the manifest.
        variants[obs_mode]["folder_sha256"] = folder_sha256(root)

    lengths = [ep.steps for ep in episodes]
    source_hash = shared_content_hash(
        np.concatenate([ep.arrays["state"] for ep in episodes]),
        np.concatenate([ep.arrays["hole_estimate"] for ep in episodes]),
        np.concatenate([schema.episode_features(ep.arrays, "notouch")[schema.ACTION_KEY] for ep in episodes]),
    )
    touch, notouch = variants["touch"], variants["notouch"]
    checks = {
        "episode_layout_match": touch["layout_sha256"] == notouch["layout_sha256"],
        "episode_lengths_match_source": touch["episode_lengths"] == lengths == notouch["episode_lengths"],
        "shared_content_match": touch["shared_content_sha256"] == notouch["shared_content_sha256"] == source_hash,
        "roundtrip_exact": all(all(v["roundtrip_exact"].values()) for v in variants.values()),
        "feature_dims_ok": all(
            v["feature_shapes"] == schema.feature_shapes(mode) and v["load_check"]["batch_shapes"]
            == {k: [min(32, v["n_frames"]), *schema.feature_shapes(mode)[k]] for k in schema.FEATURE_KEYS}
            for mode, v in variants.items()
        ),
        "dtypes_float32": all(
            set(v["feature_dtypes"].values()) == {"float32"} and set(v["load_check"]["batch_dtypes"].values())
            == {"torch.float32"} for v in variants.values()
        ),
        "loaders_agree_on_counts": all(
            v["load_check"]["n_frames"] == v["n_frames"] and v["load_check"]["n_episodes"] == v["n_episodes"]
            and v["load_check"]["fps"] == schema.FPS for v in variants.values()
        ),
        "all_finite": all(v["all_finite"] for v in variants.values()),
        "stats_ok": all(v["stats_check"]["ok"] for v in variants.values()),
        "loader_stats_equal_stats_file": all(v["load_check"]["stats_equal_stats_file"] for v in variants.values()),
        "no_leak":all(v["leak_check"]["passed"] for v in variants.values()),
        "no_leak_numeric_check_done": all(v["leak_check"]["numeric_check_done"] for v in variants.values()),
    }
    noise_reports = [v["leak_check"]["estimate_noise"] for v in variants.values()]
    # None = not evaluated (too few episodes with a known truth, or mixed noise levels).
    checks["estimate_noise_matches_sigma"] = (
        all(r["plausible"] for r in noise_reports) if all(r["evaluated"] for r in noise_reports) else None
    )
    if audit_env:
        # An audit that could not recover the truth for every episode has not shown anything.
        checks["leak_audit_complete"] = bool(
            leak_audit is not None and leak_audit["episodes_first_frame_not_reproduced"] == 0
            and all(v["leak_check"]["episodes_without_truth"] == 0 for v in variants.values())
        )
        # Raw files recorded with another finger-pad geometry (first-frame gripper width differs
        # from a fresh reset). Required for the real datasets; reported only for other targets.
        checks["audit_replay_executed_reproduces_all"] = bool(
            leak_audit is not None and leak_audit["replay"]["episodes_not_reproduced"] == 0
            and leak_audit["replay"]["episodes_replayed"] == len(episodes)
        )
        checks["raw_scene_matches_current_env"] = bool(
            leak_audit is not None and leak_audit.get("episodes_gripper_width_differs", 0) == 0
        )
    # Nothing may change a folder after its hash was taken (including the load checks above).
    checks["folder_hash_stable"] = all(folder_sha256(Path(v["root"])) == v["folder_sha256"] for v in variants.values())
    informational = {"no_leak_numeric_check_done"} | (set() if default_target else {"raw_scene_matches_current_env"})
    required = [k for k, v in checks.items() if k not in informational and v is not None]
    manifest = {
        "format": FORMAT_LABEL[fmt],
        "protocol": "CONTRACTS v1 §5",
        "generated_at": generated_at,
        "synthetic": synthetic,
        "lerobot_version": lerobot_version(),
        "raw_dir": raw_dir.as_posix(),
        "fps": schema.FPS,
        "task": schema.TASK,
        "action_label": schema.ACTION_LABEL,
        "action_label_source": f"raw '{schema.RAW_CLEAN_ACTION_KEY}' (the expert's intended action, clipped, float32; "
                               f"docs/PROTOCOL.md §10.25). '{schema.RAW_EXECUTED_ACTION_KEY}' (with the data-collection "
                               "noise) is used only by the --audit_env replay.",
        "counts": counts,
        "split": {
            "seed": split_seed,
            "val_fraction": val_fraction,
            "by": "episode",
            "train_episode_ids": train_ids,
            "val_episode_ids": val_ids,
            "n_train_episodes": len(train_ids),
            "n_val_episodes": len(val_ids),
            "train_frames": int(sum(lengths[i] for i in train_ids)),
            "val_frames": int(sum(lengths[i] for i in val_ids)),
        },
        "total_frames": int(sum(lengths)),
        "feature_shapes": {mode: schema.feature_shapes(mode) for mode in schema.OBS_MODES},
        "episode_list_sha256": episode_list_hash(episodes),
        "episodes": [
            {"episode_index": i, "raw_file": ep.file, "seed": ep.seed, "sigma_mm": ep.sigma_mm, "frames": ep.steps}
            for i, ep in enumerate(episodes)
        ],
        "normalisation": {
            "stats_scope": "train",
            "stats_frames": int(sum(lengths[i] for i in train_ids)),
            "inactive_rule": normalisation.INACTIVE_RULE,
            "masked_channels": norm["touch"][2]["masked_channels"],
            "masked_channels_notouch": norm["notouch"][2]["masked_channels"],
            "masked_channel_reasons": norm["touch"][2]["masked_channel_reasons"],
            "masked_channel_reasons_notouch": norm["notouch"][2]["masked_channel_reasons"],
            "always_masked": norm["touch"][2]["always_masked"],
            "masked_channel_names": touch["stats_check"]["masked_channel_names"],
            "n_taxels": norm["touch"][2]["n_taxels"],
            "n_active_taxels": norm["touch"][2]["n_active_taxels"],
            "taxel_std_over_largest": norm["touch"][2]["taxel_std_over_largest"],
            "protected_channels": {k: list(v) for k, v in normalisation.PROTECTED_CHANNELS.items()},
            "files": "meta/stats.json (masked, used for training); meta/stats_measured_train.json (measured, unmasked)",
        },
        "dataset_folders": {mode: {"root": v["root"], "folder_sha256": v["folder_sha256"]} for mode, v in variants.items()},
        "sensor_saturation": saturation,
        "datasets": variants,
        "leak_audit": leak_audit,
        "checks": checks,
        "required_checks": required,
        "all_checks_passed": all(checks[k] for k in required),
        "notes": [
            "Normalisation statistics of the three features are measured on the training-split frames only; "
            "inactive channels are masked (see 'normalisation').",
            "Per-episode statistics stored by the dataset library in meta/episodes are not masked; "
            "training reads meta/stats.json.",
            "Both variants hold all used episodes; the split is applied at load time by episode id.",
        ],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    # Read the manifest back and check each folder against it, as a training run would.
    matches = {mode: folder_matches_manifest(Path(v["root"]), manifest_path) for mode, v in variants.items()}
    if not all(ok for ok, _ in matches.values()):
        manifest["checks"]["folders_match_manifest"] = False
        manifest["all_checks_passed"] = False
        manifest_path.write_text(json.dumps(manifest, indent=2))
    LOG.info("manifest -> %s", manifest_path)
    for mode, (ok, reason) in matches.items():
        LOG.info("folder %s: %s (%s)", mode, "PASS" if ok else "FAIL", reason)
    LOG.info("sensor saturation (used episodes): %d of %d episodes at a §10.16 limit (%s)",
             saturation["episodes_at_limit"], saturation["n_episodes"],
             ", ".join(f"{k} {g['episodes_at_limit']}" for k, g in saturation["groups"].items()))
    for name, ok in checks.items():
        LOG.info("check %-32s %s", name,
                 "PASS" if ok else ("n/a" if ok is None or name == "no_leak_numeric_check_done"
                                    else ("WARN (not required for this target)" if name in informational else "FAIL")))
    for mode, v in variants.items():
        LOG.info("%s: episodes=%d frames=%d shapes=%s masked_channels=%s", mode, v["n_episodes"], v["n_frames"],
                 v["feature_shapes"], norm[mode][2]["masked_channels"])
    LOG.info("normalisation: stats_scope=train, active taxels %d of %d", manifest["normalisation"]["n_active_taxels"],
             manifest["normalisation"]["n_taxels"])
    LOG.info("split: train=%d episodes / %d frames, held-out=%d episodes / %d frames",
             len(train_ids), manifest["split"]["train_frames"], len(val_ids), manifest["split"]["val_frames"])
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw_dir", default=DEFAULT_RAW_DIR, help="directory of raw episode .npz files")
    parser.add_argument("--out_root", default=None, help="output root (default data/lerobot, or data/npz with --format npz)")
    parser.add_argument("--name_prefix", default=None, help="dataset name prefix (default 'tactile_'; '' for npz)")
    parser.add_argument("--manifest", default=None, help="manifest path (default data/manifest.json for the default target)")
    parser.add_argument("--format", dest="fmt", choices=sorted(BACKENDS), default="lerobot")
    parser.add_argument("--sigma_mm", type=float, default=None, help="keep only episodes generated with this noise level")
    parser.add_argument("--split_seed", type=int, default=0)
    parser.add_argument("--val_fraction", type=float, default=0.1)
    parser.add_argument("--overwrite", action="store_true", help="replace existing dataset folders written by this tool")
    parser.add_argument("--audit_env", action="store_true",
                        help="recover each episode's true hole position from the simulator for the leak check, and "
                             "replay each episode's action_executed to check it reproduces the stored episode")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    manifest = build(
        raw_dir=args.raw_dir, out_root=args.out_root, name_prefix=args.name_prefix, manifest_path=args.manifest,
        fmt=args.fmt, overwrite=args.overwrite, split_seed=args.split_seed, val_fraction=args.val_fraction,
        sigma_mm=args.sigma_mm, audit_env=args.audit_env,
    )
    return 0 if manifest["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
