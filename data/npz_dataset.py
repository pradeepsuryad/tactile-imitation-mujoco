"""Loader for the npz fallback dataset format (docs/PROTOCOL.md §5).

Used only when the LeRobot dataset format is unavailable. Items mirror what a LeRobot dataset
returns for these features: float32 tensors under ``observation.state``,
``observation.environment_state`` and ``action``, plus index fields and the task string.
``delta_indices`` gives temporal windows the same way LeRobot's ``delta_timestamps`` does
(frame offsets instead of seconds), clamped at episode boundaries with a ``<key>_is_pad`` mask.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from data import schema


class NpzEpisodeDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        root: str | Path,
        episodes: list[int] | None = None,
        delta_indices: dict[str, list[int]] | None = None,
    ) -> None:
        self.root = Path(root)
        self.info: dict = json.loads((self.root / "meta" / "info.json").read_text())
        self.stats: dict = json.loads((self.root / "meta" / "stats.json").read_text())
        self.fps: int = int(self.info["fps"])
        self.task: str = str(self.info["task"])
        self.features: dict = self.info["features"]
        all_ids = list(range(int(self.info["total_episodes"])))
        self.episodes: list[int] = all_ids if episodes is None else sorted(int(e) for e in episodes)
        unknown = set(self.episodes) - set(all_ids)
        if unknown:
            raise ValueError(f"unknown episode ids {sorted(unknown)}")
        self.delta_indices = {k: [int(d) for d in v] for k, v in (delta_indices or {}).items()}

        cols: dict[str, list[np.ndarray]] = {}
        bounds: list[tuple[int, int]] = []
        start = 0
        for ep in self.episodes:
            with np.load(self.root / "episodes" / f"episode_{ep:06d}.npz", allow_pickle=False) as npz:
                n = int(npz[schema.ACTION_KEY].shape[0])
                for key in npz.files:
                    cols.setdefault(key, []).append(np.asarray(npz[key]))
            bounds.extend([(start, start + n)] * n)
            start += n
        self._cols = {k: torch.from_numpy(np.concatenate(v)) for k, v in cols.items()}
        self._bounds = bounds

    @property
    def num_episodes(self) -> int:
        return len(self.episodes)

    @property
    def num_frames(self) -> int:
        return len(self._bounds)

    def __len__(self) -> int:
        return len(self._bounds)

    def __getitem__(self, idx: int) -> dict:
        lo, hi = self._bounds[idx]
        item: dict = {k: v[idx] for k, v in self._cols.items()}
        for key, deltas in self.delta_indices.items():
            wanted = [idx + d for d in deltas]
            clamped = [min(max(j, lo), hi - 1) for j in wanted]
            item[key] = self._cols[key][clamped]
            item[f"{key}_is_pad"] = torch.tensor([j < lo or j >= hi for j in wanted], dtype=torch.bool)
        item["task"] = self.task
        return item
