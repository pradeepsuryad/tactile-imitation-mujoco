"""Dataset tests (docs/PROTOCOL.md §5, §10.7, §10.8).

Run on the real datasets (data/lerobot/tactile_*, once make datasets has built them) and on the
synthetic development datasets (data/lerobot/_synth_*). Values are read straight from the
parquet files and hashes are recomputed here, so the checks do not reuse the builder's code.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from tests.helpers import REPO_ROOT, episode_lengths, read_lerobot_frames

STATE, ENV_STATE, ACTION = "observation.state", "observation.environment_state", "action"
DIMS = {"touch": {STATE: 4, ENV_STATE: 26, ACTION: 3}, "notouch": {STATE: 4, ENV_STATE: 2, ACTION: 3}}
TASK = "insert the peg into the hole"
KINDS = {
    "real": (REPO_ROOT / "data" / "manifest.json", "tactile_"),
    "synth": (REPO_ROOT / "data" / "lerobot" / "_synth_manifest.json", "_synth_"),
}


class Pair:
    def __init__(self, kind: str):
        manifest_path, prefix = KINDS[kind]
        self.kind = kind
        if not manifest_path.exists():
            pytest.skip(f"{manifest_path.relative_to(REPO_ROOT).as_posix()} does not exist yet")
        self.manifest = json.loads(manifest_path.read_text())
        if self.manifest.get("format") != "lerobot":
            pytest.skip(f"{kind} datasets use format {self.manifest.get('format')!r}; these tests read LeRobot parquet")
        self.roots = {mode: REPO_ROOT / "data" / "lerobot" / f"{prefix}{mode}" for mode in DIMS}
        for root in self.roots.values():
            if not (root / "meta" / "info.json").exists():
                pytest.skip(f"{root.relative_to(REPO_ROOT).as_posix()} does not exist yet")
        self.frames = {mode: read_lerobot_frames(root) for mode, root in self.roots.items()}
        self.info = {mode: json.loads((root / "meta" / "info.json").read_text()) for mode, root in self.roots.items()}


@pytest.fixture(scope="module", params=list(KINDS))
def pair(request) -> Pair:
    return Pair(request.param)


def _sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# --------------------------------------------------------------------------- loading
def test_both_variants_load_with_lerobot(pair):
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    for mode, root in pair.roots.items():
        repo_id = pair.manifest["datasets"][mode]["repo_id"]
        dataset = LeRobotDataset(repo_id, root=root)
        assert len(dataset) == len(pair.frames[mode][ACTION])
        assert int(dataset.meta.fps) == 20
        assert int(dataset.meta.total_episodes) == len(episode_lengths(pair.frames[mode]))
        item = dataset[0]
        for key, dim in DIMS[mode].items():
            assert tuple(item[key].shape) == (dim,), f"{mode} {key}: {tuple(item[key].shape)}"
            assert item[key].dtype == torch.float32
        assert item["task"] == TASK
        batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)))
        for key, dim in DIMS[mode].items():
            assert batch[key].shape[1:] == (dim,)


# --------------------------------------------------------------------------- schema
def test_feature_dims_and_dtypes(pair):
    for mode, frames in pair.frames.items():
        features = pair.info[mode]["features"]
        for key, dim in DIMS[mode].items():
            assert frames[key].ndim == 2 and frames[key].shape[1] == dim, f"{mode} {key}: {frames[key].shape}"
            assert list(features[key]["shape"]) == [dim]
            assert features[key]["dtype"] == "float32"
            assert np.all(np.isfinite(frames[key])), f"{mode} {key} has non-finite values"
        extra = {k for k in features if k.startswith("observation") or k == "action"} - set(DIMS[mode])
        assert not extra, f"{mode} has unexpected features {sorted(extra)}"


def test_fps_and_frame_bookkeeping(pair):
    for mode, frames in pair.frames.items():
        assert pair.info[mode]["fps"] == 20
        assert pair.info[mode]["total_frames"] == len(frames[ACTION])
        assert pair.info[mode]["total_episodes"] == len(episode_lengths(frames))
        assert np.array_equal(np.sort(frames["index"]), np.arange(len(frames["index"])))
        for episode in np.unique(frames["episode_index"]):
            rows = frames["episode_index"] == episode
            frame_index = frames["frame_index"][rows]
            assert np.array_equal(frame_index, np.arange(rows.sum())), f"{mode} episode {episode}"
            np.testing.assert_allclose(frames["timestamp"][rows], frame_index / 20.0, atol=1e-6)


def test_identical_episode_ids_and_frame_counts(pair):
    touch, notouch = (episode_lengths(pair.frames[m]) for m in ("touch", "notouch"))
    assert touch == notouch
    assert sorted(touch) == list(range(len(touch))), "episode ids must be 0..N-1"
    assert len(pair.frames["touch"][ACTION]) == len(pair.frames["notouch"][ACTION])


def test_variants_share_state_action_and_hole_estimate(pair):
    touch, notouch = pair.frames["touch"], pair.frames["notouch"]
    np.testing.assert_array_equal(touch["episode_index"], notouch["episode_index"])
    np.testing.assert_array_equal(touch[STATE], notouch[STATE])
    np.testing.assert_array_equal(touch[ACTION], notouch[ACTION])
    np.testing.assert_array_equal(touch[ENV_STATE][:, :2], notouch[ENV_STATE])


def test_normalisation_stats_exist_and_are_finite(pair):
    for mode, root in pair.roots.items():
        stats = json.loads((root / "meta" / "stats.json").read_text())
        for key, dim in DIMS[mode].items():
            for name in ("mean", "std", "min", "max"):
                values = np.asarray(stats[key][name], dtype=np.float64).ravel()
                assert values.shape == (dim,), f"{mode} {key} {name}: {values.shape}"
                assert np.all(np.isfinite(values)), f"{mode} {key} {name} is not finite"
            assert np.all(np.asarray(stats[key]["std"], dtype=np.float64) > 0), f"{mode} {key} has a zero std"


def _builder_has_mask_function() -> bool:
    import importlib

    builder = importlib.import_module("data.build_datasets")
    return any("mask" in name.lower() and callable(obj) for name, obj in vars(builder).items())


def test_stats_follow_the_normalisation_rule(pair):
    """docs/PROTOCOL.md §10.10, checked against the frames on disk: statistics come from the scope
    the manifest names; inactive channels (std < 1e-6, or a taxel below 10% of the largest taxel
    std) are masked with mean 0, std 1e6, min -1e6, max 1e6; active channels keep their measured
    statistics; no state or action channel is masked."""
    norm = pair.manifest.get("normalisation")
    if norm is None:
        if _builder_has_mask_function():
            pytest.fail(f"the {pair.kind} manifest has no 'normalisation' block; rebuild the datasets (§10.10)")
        for mode, root in pair.roots.items():   # builder predates §10.10: plain all-frame statistics
            stats = json.loads((root / "meta" / "stats.json").read_text())
            for key in DIMS[mode]:
                np.testing.assert_allclose(stats[key]["mean"], pair.frames[mode][key].mean(axis=0), atol=1e-4)
        pytest.skip("data/build_datasets.py does not implement docs/PROTOCOL.md §10.10 yet; checked plain statistics")
    for field in ("stats_scope", "inactive_rule", "masked_channels", "n_active_taxels"):
        assert field in norm, f"manifest normalisation block is missing {field!r}"
    assert norm["stats_scope"] in ("train", "all")
    # docs/PROTOCOL.md §10.10 (amended): the gripper width is masked by design; the manifest says why.
    reasons = (norm.get("masked_channel_reasons") or {}).get("observation.state", {})
    assert "3" in reasons, f"the {pair.kind} manifest does not record why observation.state[3] is masked"
    n_episodes = len(episode_lengths(pair.frames["touch"]))
    scope_ids = pair.manifest["split"]["train_episode_ids"] if norm["stats_scope"] == "train" else list(range(n_episodes))

    masked_taxels = None
    for mode, root in pair.roots.items():
        stats = json.loads((root / "meta" / "stats.json").read_text())
        rows = np.isin(pair.frames[mode]["episode_index"], scope_ids)
        for key, dim in DIMS[mode].items():
            values = pair.frames[mode][key][rows].astype(np.float64)
            std = values.std(axis=0)
            inactive = set(np.flatnonzero(std < 1e-6).tolist())
            if key == ENV_STATE and mode == "touch":
                taxel_std = std[2:20]
                inactive |= {2 + int(i) for i in np.flatnonzero(taxel_std < 0.1 * taxel_std.max())}
            if key == "observation.state":
                inactive.add(3)   # gripper width: masked by design (docs/PROTOCOL.md §10.10)
            written = {name: np.asarray(stats[key][name], dtype=np.float64).ravel() for name in ("mean", "std", "min", "max")}
            masked = set(np.flatnonzero(written["std"] >= 1e5).tolist())
            assert masked == inactive, f"{mode} {key}: masked {sorted(masked)}, inactive by the rule {sorted(inactive)}"
            if key != ENV_STATE:
                protected = {0, 1, 2} if key == "observation.state" else set(range(dim))
                assert not (masked & protected), f"{mode} {key}: an ee-position or action channel is masked: {sorted(masked)}"
            for index in sorted(masked):
                got = [written[name][index] for name in ("mean", "std", "min", "max")]
                assert got == [0.0, 1e6, -1e6, 1e6], f"{mode} {key}[{index}] mask values are {got}"
            active = sorted(set(range(dim)) - masked)
            np.testing.assert_allclose(written["mean"][active], values.mean(axis=0)[active], rtol=1e-3, atol=1e-5)
            np.testing.assert_allclose(written["std"][active], std[active], rtol=2e-2, atol=1e-7)
            np.testing.assert_allclose(written["min"][active], values.min(axis=0)[active], rtol=1e-5, atol=1e-7)
            np.testing.assert_allclose(written["max"][active], values.max(axis=0)[active], rtol=1e-5, atol=1e-7)
            if key == ENV_STATE and mode == "touch":
                masked_taxels = {i for i in masked if 2 <= i < 20}
    assert norm["n_active_taxels"] == 18 - len(masked_taxels)


# --------------------------------------------------------------------------- manifest
def test_manifest_counts_shapes_and_version(pair):
    import lerobot

    manifest = pair.manifest
    counts = manifest["counts"]
    n_episodes = len(episode_lengths(pair.frames["touch"]))
    assert counts["generated"] >= counts["successful"] >= counts["used"] == n_episodes
    assert manifest["format"] == "lerobot"
    assert manifest["lerobot_version"] == lerobot.__version__
    assert manifest["fps"] == 20 and manifest["task"] == TASK
    for mode, dims in DIMS.items():
        assert {k: list(v) for k, v in manifest["feature_shapes"][mode].items()} == {k: [d] for k, d in dims.items()}
    assert manifest["total_frames"] == len(pair.frames["touch"][ACTION])
    assert manifest["all_checks_passed"] is True, f"builder checks: {manifest['checks']}"
    assert manifest["synthetic"] is (pair.kind == "synth")


def test_manifest_split_is_by_episode_90_10_with_seed_0(pair):
    split = pair.manifest["split"]
    train, val = split["train_episode_ids"], split["val_episode_ids"]
    n = len(episode_lengths(pair.frames["touch"]))
    assert split["seed"] == 0 and split["by"] == "episode"
    assert not set(train) & set(val), "an episode is in both splits"
    assert sorted(train + val) == list(range(n)), "the split must cover every episode exactly once"
    assert len(val) == max(1, round(0.1 * n)), f"{len(val)} held-out of {n} episodes is not 10%"
    perm = np.random.default_rng(0).permutation(n)
    assert val == sorted(int(i) for i in perm[: len(val)]), "split is not the seed-0 permutation split"
    lengths = episode_lengths(pair.frames["touch"])
    assert split["train_frames"] == sum(lengths[i] for i in train)
    assert split["val_frames"] == sum(lengths[i] for i in val)


def test_manifest_hashes_match_the_files_on_disk(pair):
    manifest = pair.manifest
    episodes = manifest["episodes"]
    lengths = episode_lengths(pair.frames["touch"])
    assert [ep["episode_index"] for ep in episodes] == sorted(lengths)
    assert [ep["frames"] for ep in episodes] == [lengths[i] for i in sorted(lengths)]
    listed = _sha256_json([[ep["episode_index"], ep["raw_file"], ep["seed"], ep["frames"]] for ep in episodes])
    assert manifest["episode_list_sha256"] == listed, "episode-list hash does not match the listed episodes"

    layout, content = {}, {}
    for mode, frames in pair.frames.items():
        ids = sorted(episode_lengths(frames))
        layout[mode] = _sha256_json([[i, episode_lengths(frames)[i]] for i in ids])
        digest = hashlib.sha256()
        for arr in (frames[STATE], frames[ENV_STATE][:, :2], frames[ACTION]):
            digest.update(np.ascontiguousarray(arr, dtype="<f4").tobytes())
        content[mode] = digest.hexdigest()
        assert manifest["datasets"][mode]["layout_sha256"] == layout[mode], f"{mode} layout hash is stale"
        assert manifest["datasets"][mode]["shared_content_sha256"] == content[mode], f"{mode} content hash is stale"
    assert layout["touch"] == layout["notouch"]
    assert content["touch"] == content["notouch"]


# --------------------------------------------------------------------------- real data only
def _raw(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as npz:
        return {k: np.asarray(npz[k]) for k in npz.files}


def test_real_datasets_hold_exactly_the_successful_expert_episodes():
    pair = Pair("real")
    raw_dir = REPO_ROOT / pair.manifest["raw_dir"]
    assert raw_dir.resolve() == (REPO_ROOT / "data" / "raw").resolve(), "the real datasets must come from data/raw"
    files = sorted(raw_dir.glob("ep_*.npz"))
    assert files, "data/raw is empty but the real datasets exist"
    raws = {p.name: _raw(p) for p in files}
    successful = sorted(name for name, r in raws.items() if bool(r["success"]))
    counts = pair.manifest["counts"]
    assert counts["generated"] == len(files)
    assert counts["successful"] == len(successful)
    assert [ep["raw_file"] for ep in pair.manifest["episodes"]] == successful, (
        "the datasets must use every successful episode, and only those, in file order"
    )
    touch = pair.frames["touch"]
    for ep in pair.manifest["episodes"]:
        raw = raws[ep["raw_file"]]
        assert int(raw["seed"]) == ep["seed"]
        rows = touch["episode_index"] == ep["episode_index"]
        steps = int(rows.sum())
        np.testing.assert_array_equal(touch[STATE][rows], raw["state"][:steps])
        np.testing.assert_array_equal(touch[ACTION][rows], raw["action_clean"][:steps])  # §10.25 clean label
        expected = np.concatenate([raw["hole_estimate"], raw["touch_taxels"], raw["wrist_ft"]], axis=1)[:steps]
        np.testing.assert_array_equal(touch[ENV_STATE][rows], expected)
        assert steps == int(raw["steps"])


def test_real_datasets_are_not_synthetic_and_synthetic_data_stays_out_of_results():
    for path in (REPO_ROOT / "results").rglob("*") if (REPO_ROOT / "results").exists() else []:
        assert "synth" not in path.name.lower(), f"synthetic artefact in results/: {path}"
    manifest_path = KINDS["real"][0]
    if not manifest_path.exists():
        pytest.skip("data/manifest.json does not exist yet (run make datasets)")
    manifest = json.loads(manifest_path.read_text())
    assert manifest["synthetic"] is False
    assert "_scratch" not in manifest["raw_dir"] and "synth" not in manifest["raw_dir"]
