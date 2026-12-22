"""Exact in-memory data path for LeRobot 0.7.0 training (docs/PROTOCOL.md §10.27).

``FastLeRobotDataset`` wraps a loaded ``LeRobotDataset`` and preloads every tabular column
once, by reading it through LeRobot's own HF transform, into one tensor per column. Its
``__getitem__`` / ``__getitems__`` then rebuild each item the way
``lerobot.datasets.dataset_reader.DatasetReader.get_items`` does:

* the base row (every column, same key order), with the item's own values;
* for every key with a delta window: absolute positions ``index + deltas``, a boolean
  ``<key>_is_pad`` mask for positions outside ``[dataset_from_index, dataset_to_index)``
  of the item's episode, positions clamped to the episode, mapped to rows through the
  same absolute-to-relative index map, and stacked;
* ``task``: the task string, looked up with LeRobot's ``task_name``.

Only the dataset object changes. LeRobot's own DataLoader, ``EpisodeAwareSampler`` and
collate function are untouched, so the sampling order is untouched. Every other attribute
(``meta``, ``episodes``, ``absolute_to_relative_idx``, ``num_frames``, ...) is read from
the wrapped dataset.

Scope guard: datasets with video or image keys, image transforms, or non-tensor columns
(language columns) are refused with ``UnsupportedDataset``; this project has none.

Use in training (``policies/train.py``, ``--fast_data``)::

    from policies import fastdata
    with fastdata.patched(lerobot_train):      # lerobot.scripts.lerobot_train module
        lerobot_train.main()
    info = fastdata.LAST_INFO                    # what was wrapped, preload time

``patched`` replaces ``lerobot_train.make_train_eval_datasets`` for the duration of the
block by a wrapper that calls the original and wraps the train dataset (the held-out
dataset, ``None`` with ``eval_split=0``, is wrapped too if present).
"""

from __future__ import annotations

import contextlib
import time
from typing import Any, Callable, Iterator

import numpy as np
import torch

__all__ = ["FastLeRobotDataset", "UnsupportedDataset", "wrap", "install", "patched", "LAST_INFO"]

PRELOAD_CHUNK = 8192

# Filled by the patched factory: one entry per wrapped dataset.
LAST_INFO: dict[str, Any] = {}


class UnsupportedDataset(RuntimeError):
    """The dataset has a feature the exact fast path does not reproduce."""


class FastLeRobotDataset(torch.utils.data.Dataset):
    """In-memory, item-for-item identical replacement for a map-style ``LeRobotDataset``."""

    def __init__(self, base: Any) -> None:
        start = time.perf_counter()
        reader = base._ensure_reader()
        meta = base.meta
        if len(meta.video_keys) > 0 or len(meta.camera_keys) > 0:
            raise UnsupportedDataset(f"video/image keys present: {meta.camera_keys}")
        if getattr(base, "image_transforms", None) is not None:
            raise UnsupportedDataset("image transforms are set")
        if getattr(meta, "has_language_columns", False):
            raise UnsupportedDataset("language columns present")
        hf = base.hf_dataset
        n = len(hf)
        if n != len(base):
            raise UnsupportedDataset(f"hf_dataset has {n} rows, dataset length {len(base)}")

        # Every column, read through LeRobot's own transform (hf_transform_to_torch), then stacked.
        parts: dict[str, list[torch.Tensor]] = {}
        keys: list[str] | None = None
        for lo in range(0, n, PRELOAD_CHUNK):
            rows = hf[list(range(lo, min(n, lo + PRELOAD_CHUNK)))]
            if keys is None:
                keys = list(rows.keys())
            for key in keys:
                values = rows[key]
                for v in values:
                    if not isinstance(v, torch.Tensor):
                        raise UnsupportedDataset(f"column {key!r} holds {type(v).__name__}, not tensors")
                parts.setdefault(key, []).append(torch.stack(values))
        assert keys is not None, "empty dataset"
        self._keys: list[str] = keys
        self._cols: dict[str, torch.Tensor] = {k: torch.cat(parts[k]) for k in keys}
        for required in ("index", "episode_index", "task_index"):
            if required not in self._cols:
                raise UnsupportedDataset(f"column {required!r} missing")

        index = self._cols["index"].numpy().astype(np.int64).reshape(n)
        episode = self._cols["episode_index"].numpy().astype(np.int64).reshape(n)
        self._abs = index
        # Episode bounds per row, from the same metadata table DatasetReader reads.
        ep_start = np.empty(n, dtype=np.int64)
        ep_end = np.empty(n, dtype=np.int64)
        for ep in np.unique(episode):
            rec = meta.episodes[int(ep)]
            mask = episode == ep
            ep_start[mask] = int(rec["dataset_from_index"])
            ep_end[mask] = int(rec["dataset_to_index"])
        self._ep_start = ep_start
        self._ep_end = ep_end

        # Absolute -> relative row map; identity when the dataset is not episode-filtered.
        a2r = reader.absolute_to_relative_idx
        if a2r is None:
            self._a2r: np.ndarray | None = None
        else:
            table = np.full(int(max(a2r)) + 1, -1, dtype=np.int64)
            for a, r in a2r.items():
                table[int(a)] = int(r)
            self._a2r = table

        self._delta: dict[str, np.ndarray] = {}
        if reader.delta_indices is not None:
            for key, deltas in reader.delta_indices.items():
                if key in meta.video_keys:
                    continue
                if key not in self._cols:
                    raise UnsupportedDataset(f"delta key {key!r} is not a column")
                self._delta[key] = np.asarray(deltas, dtype=np.int64)
        self._delta_all_keys = list(reader.delta_indices) if reader.delta_indices is not None else []

        # task_index -> task string, with LeRobot's own lookup.
        from lerobot.datasets.utils import task_name

        self._tasks = {int(t): task_name(meta.tasks, int(t)) for t in np.unique(self._cols["task_index"].numpy())}

        self._base = base
        self.preload_s = time.perf_counter() - start
        self.nbytes = int(sum(t.numel() * t.element_size() for t in self._cols.values()))

    # Everything not defined here (meta, episodes, absolute_to_relative_idx, num_frames, ...)
    # comes from the wrapped LeRobotDataset.
    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name == "_base" or "_base" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self.__dict__["_base"], name)

    def __len__(self) -> int:
        return len(self._base)

    def __getitem__(self, idx: int | slice) -> dict | list[dict]:
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(len(self)))]
        return self.__getitems__([idx])[0]

    def __getitems__(self, indices: list[int]) -> list[dict]:
        if len(indices) == 0:
            return []
        rows = np.asarray([int(i) for i in indices], dtype=np.int64)
        n = len(self)
        if rows.min() < -n or rows.max() >= n:
            raise IndexError(f"index out of range for {n} rows")
        rows = np.where(rows < 0, rows + n, rows)
        rows_t = torch.from_numpy(rows)
        b = len(rows)

        base = {key: self._cols[key][rows_t] for key in self._keys}
        items: list[dict] = [{key: base[key][i] for key in self._keys} for i in range(b)]

        if self._delta_all_keys:
            anchor = self._abs[rows][:, None]
            start = self._ep_start[rows][:, None]
            end = self._ep_end[rows][:, None]
            pads: dict[str, torch.Tensor] = {}
            windows: dict[str, torch.Tensor] = {}
            for key, deltas in self._delta.items():
                positions = anchor + deltas[None, :]
                pad = (positions < start) | (positions >= end)
                clamped = np.clip(positions, start, end - 1)
                rel = clamped if self._a2r is None else self._a2r[clamped]
                windows[key] = self._cols[key][torch.from_numpy(rel)]
                pads[key] = torch.from_numpy(pad)
            # Same key order as DatasetReader.get_items: padding masks are added first (after the
            # base keys), then the windows overwrite the base values of their keys in place.
            for i, item in enumerate(items):
                for key in self._delta:
                    item[f"{key}_is_pad"] = pads[key][i]
                for key in self._delta:
                    item[key] = windows[key][i]

        for item in items:
            item["task"] = self._tasks[int(item["task_index"])]
        return items

    def __repr__(self) -> str:
        return f"FastLeRobotDataset({len(self)} rows, {self.nbytes} bytes, wraps {type(self._base).__name__})"


def wrap(dataset: Any) -> Any:
    """Wrap a map-style ``LeRobotDataset`` (``None`` passes through)."""
    if dataset is None or isinstance(dataset, FastLeRobotDataset):
        return dataset
    return FastLeRobotDataset(dataset)


def _record(name: str, ds: Any) -> None:
    if isinstance(ds, FastLeRobotDataset):
        LAST_INFO[name] = {"rows": len(ds), "bytes": ds.nbytes, "preload_s": round(ds.preload_s, 3),
                           "delta_keys": sorted(ds._delta)}


def install(lerobot_train_module: Any) -> Callable[[], None]:
    """Patch ``make_train_eval_datasets`` of the given module; returns the function that undoes it."""
    original = lerobot_train_module.make_train_eval_datasets
    if getattr(original, "_fastdata_wrapper", False):
        return lambda: None

    def fast_make_train_eval_datasets(cfg: Any) -> tuple[Any, Any]:
        if getattr(cfg.dataset, "streaming", False):
            raise UnsupportedDataset("streaming datasets are not supported by the fast data path")
        train_ds, eval_ds = original(cfg)
        LAST_INFO.clear()
        train_ds, eval_ds = wrap(train_ds), wrap(eval_ds)
        _record("train", train_ds)
        _record("eval", eval_ds)
        print(f"[fastdata] in-memory dataset: {LAST_INFO}", flush=True)
        return train_ds, eval_ds

    fast_make_train_eval_datasets._fastdata_wrapper = True  # type: ignore[attr-defined]
    lerobot_train_module.make_train_eval_datasets = fast_make_train_eval_datasets

    def uninstall() -> None:
        lerobot_train_module.make_train_eval_datasets = original

    return uninstall


@contextlib.contextmanager
def patched(lerobot_train_module: Any, enabled: bool = True) -> Iterator[None]:
    """Context manager around ``install``; a no-op when ``enabled`` is false."""
    if not enabled:
        yield
        return
    uninstall = install(lerobot_train_module)
    try:
        yield
    finally:
        uninstall()
