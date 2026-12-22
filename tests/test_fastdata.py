"""Tests for the exact in-memory data path (policies/fastdata, docs/PROTOCOL.md §10.27)."""

from __future__ import annotations

import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lerobot")

from policies import fastdata  # noqa: E402
from policies.fastdata.proof import compare_items  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SYNTH = REPO / "data" / "lerobot" / "_synth_touch"
FPS = 20
WINDOWS = {
    "act": {"action": [i / FPS for i in range(20)]},
    "diffusion": {
        "observation.state": [-1 / FPS, 0.0],
        "observation.environment_state": [-1 / FPS, 0.0],
        "action": [i / FPS for i in range(-1, 15)],
    },
}


def _dataset(window: dict, episodes: list[int] | None):
    from lerobot.datasets import LeRobotDataset

    return LeRobotDataset(f"local/{SYNTH.name}", root=SYNTH, episodes=episodes, delta_timestamps=window,
                          return_uint8=True, tolerance_s=1e-4)


@pytest.mark.skipif(not (SYNTH / "meta" / "info.json").is_file(), reason="synthetic dataset not built")
@pytest.mark.parametrize("policy", sorted(WINDOWS))
@pytest.mark.parametrize("episodes", [None, [0, 2, 3, 5, 7, 11, 13, 17, 19]])
def test_every_item_identical(policy: str, episodes: list[int] | None) -> None:
    ds = _dataset(WINDOWS[policy], episodes)
    fast = fastdata.FastLeRobotDataset(ds)
    assert len(fast) == len(ds)
    for i in range(len(ds)):
        assert compare_items(ds[i], fast[i]) is None, i
    idx = [5, 0, len(ds) - 1, 5, 17]  # unordered, repeated, last row
    for a, b in zip(ds.__getitems__(idx), fast.__getitems__(idx), strict=True):
        assert compare_items(a, b) is None
    # Attributes the training script reads come from the wrapped dataset.
    assert fast.meta is ds.meta and fast.episodes == ds.episodes
    assert fast.absolute_to_relative_idx == ds.absolute_to_relative_idx


@pytest.mark.skipif(not (SYNTH / "meta" / "info.json").is_file(), reason="synthetic dataset not built")
def test_padding_present_at_episode_edges() -> None:
    ds = _dataset(WINDOWS["diffusion"], None)
    fast = fastdata.FastLeRobotDataset(ds)
    first = fast[0]
    assert bool(first["observation.state_is_pad"][0]) and not bool(first["observation.state_is_pad"][1])
    assert torch.equal(first["observation.state"][0], first["observation.state"][1])  # clamped to row 0
    assert bool(fast[len(fast) - 1]["action_is_pad"][-1])


def test_compare_items_detects_differences() -> None:
    a = {"x": torch.zeros(3), "m": torch.zeros(2, dtype=torch.bool), "task": "t"}
    assert compare_items(a, dict(a)) is None
    assert compare_items(a, {**a, "x": torch.tensor([0.0, 0.0, 1e-12])}) is not None
    assert compare_items(a, {**a, "x": torch.zeros(3, dtype=torch.float64)}) is not None
    assert compare_items(a, {**a, "task": "u"}) is not None
    assert compare_items(a, {"m": a["m"], "x": a["x"], "task": "t"}) is not None  # key order


def test_install_patches_and_restores() -> None:
    sentinel_train, sentinel_eval = object(), None
    module = types.SimpleNamespace(make_train_eval_datasets=lambda cfg: (sentinel_train, sentinel_eval))
    original = module.make_train_eval_datasets
    calls = []
    fastdata_wrap = fastdata.wrap
    try:
        fastdata.wrap = lambda d: calls.append(d) or d  # type: ignore[assignment]
        with fastdata.patched(module):
            assert module.make_train_eval_datasets is not original
            cfg = types.SimpleNamespace(dataset=types.SimpleNamespace(streaming=False))
            assert module.make_train_eval_datasets(cfg) == (sentinel_train, None)
        assert module.make_train_eval_datasets is original
        with fastdata.patched(module, enabled=False):
            assert module.make_train_eval_datasets is original
    finally:
        fastdata.wrap = fastdata_wrap  # type: ignore[assignment]
    assert calls == [sentinel_train, None]
