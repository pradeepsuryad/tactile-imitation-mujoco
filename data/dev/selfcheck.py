"""Development checks for the dataset tooling. Usage: python data/dev/selfcheck.py SCRATCH_DIR

Everything here runs on synthetic episodes and writes only under SCRATCH_DIR.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

from data import audit, build_datasets as bd, make_synth, schema

scratch = Path(sys.argv[1])
results: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (" | " + detail if detail else ""), flush=True)


# 1. split: deterministic, disjoint, 90/10
tr, va = bd.split_episodes(240, seed=0)
tr2, va2 = bd.split_episodes(240, seed=0)
record("split 240 -> 216/24, disjoint, repeatable",
       (len(tr), len(va)) == (216, 24) and not set(tr) & set(va) and (tr, va) == (tr2, va2)
       and sorted(tr + va) == list(range(240)), f"first val ids {va[:5]}")
record("split edge cases", bd.split_episodes(1) == ([0], []) and len(bd.split_episodes(2)[1]) == 1
       and len(bd.split_episodes(5)[1]) == 1)

# 2. raw loading: failures filtered, invalid files rejected, extra keys ignored
raw = scratch / "selfcheck_raw"
if raw.exists():
    shutil.rmtree(raw)
make_synth.write_synthetic_raw(raw, n_episodes=8, n_failed=2, seed=1)
rng = np.random.default_rng(5)
bad = make_synth.synth_episode(rng, seed=1, success=True)
bad["wrist_ft"][3, 2] = np.nan
np.savez(raw / "zz_nan.npz", **bad)
bad = make_synth.synth_episode(rng, seed=2, success=True)
bad["touch_taxels"] = bad["touch_taxels"][:, :17]
np.savez(raw / "zz_shape.npz", **bad)
bad = make_synth.synth_episode(rng, seed=3, success=True)
del bad["action_clean"]
np.savez(raw / "zz_missing.npz", **bad)
episodes, counts = bd.load_raw_dir(raw)
record("raw counts: 11 generated, 6 successful+used, 2 expert failures, 3 invalid",
       (counts["generated"], counts["successful"], counts["used"], counts["expert_failures_filtered"],
        counts["rejected_invalid"]) == (11, 6, 6, 2, 3), str({k: v for k, v in counts.items() if k != "rejected"}))

# 3. leak check: negative control (must fire) and clean case (must not)
def columns_for(eps: list, mode: str) -> dict:
    cols = {k: np.concatenate([schema.episode_features(e.arrays, mode)[k] for e in eps]) for k in schema.FEATURE_KEYS}
    cols["episode_index"] = np.concatenate([np.full(e.steps, i) for i, e in enumerate(eps)])
    return cols

clean = bd.leak_check(episodes, columns_for(episodes, "touch"))
record("leak check passes on clean synthetic data", clean["passed"] and clean["episodes_with_truth_checked"] == 6,
       f"min gap {clean['min_gap_to_truth_m']:.2e} m")
for mode in schema.OBS_MODES:
    cols = columns_for(episodes, mode)
    leaked = cols[schema.ENV_STATE_KEY].copy()
    rows = cols["episode_index"] == 2
    leaked[rows, :2] = episodes[2].true_hole_xy.astype(np.float32)
    cols[schema.ENV_STATE_KEY] = leaked
    rep = bd.leak_check(episodes, cols)
    record(f"leak check fires when the true xy is planted ({mode})",
           not rep["passed"] and rep["n_leaks"] >= 1 and rep["leaks"][0]["episode_index"] == 2,
           f"n_leaks={rep['n_leaks']}")

# 4. audit helper with a stand-in simulator
class FakeEnv:
    def __init__(self, eps: list, shift: float) -> None:
        self.by_seed = {e.seed: e for e in eps}
        self.shift = shift
        self.cur = None

    def reset(self, seed: int) -> dict:
        self.cur = self.by_seed[seed]
        return {"hole_estimate": self.cur.arrays["hole_estimate"][0] + self.shift, "state": self.cur.arrays["state"][0]}

    def step(self, action: np.ndarray):
        return {}, 0.0, False, False, {"true_hole_xy": np.array([0.5, 0.0]) + 1e-3 * self.cur.seed % 7}

truth_backup = [e.true_hole_xy for e in episodes]
for e in episodes:
    e.true_hole_xy = None
rep_ok = audit.attach_truth_from_env(episodes, env_factory=lambda s: FakeEnv(episodes, 0.0))
got = all(e.true_hole_xy is not None for e in episodes)
for e in episodes:
    e.true_hole_xy = None
rep_bad = audit.attach_truth_from_env(episodes, env_factory=lambda s: FakeEnv(episodes, 1e-3))
none = all(e.true_hole_xy is None for e in episodes)
record("audit: truth attached only when the first frame is reproduced",
       got and none and rep_ok["episodes_truth_recovered"] == 6 and rep_bad["episodes_first_frame_not_reproduced"] == 6)
for e, t in zip(episodes, truth_backup):
    e.true_hole_xy = t

# 5. synthetic episodes are refused for a real dataset root
try:
    bd.build(raw_dir=raw, out_root="data/lerobot", name_prefix="tactile_", manifest_path=scratch / "x.json")
    record("synthetic episodes refused for real dataset names", False)
except RuntimeError as exc:
    record("synthetic episodes refused for real dataset names", "synthetic" in str(exc))

# 6. npz fallback backend end to end (kept working in case it is ever needed)
m = bd.build(raw_dir=raw, out_root=scratch / "selfcheck_npz", name_prefix="", fmt="npz", overwrite=True,
             manifest_path=scratch / "selfcheck_npz" / "manifest.json")
record("npz fallback backend: all checks pass", m["all_checks_passed"] and m["format"] == "npz_fallback",
       str(m["checks"]))
from data.npz_dataset import NpzEpisodeDataset

ds = NpzEpisodeDataset(scratch / "selfcheck_npz" / "touch", delta_indices={"action": list(range(20))})
last = ds[len(ds) - 1]
record("npz loader: action chunk (20,3) with padding at the episode end",
       tuple(last["action"].shape) == (20, 3) and last["action_is_pad"].tolist() == [False] + [True] * 19)

# 7. LeRobot datasets: temporal windows as the policies will request them
from lerobot.datasets.lerobot_dataset import LeRobotDataset

fps = schema.FPS
for mode in schema.OBS_MODES:
    root = Path("data/lerobot") / f"_synth_{mode}"
    ds = LeRobotDataset(
        f"local/_synth_{mode}", root=root,
        delta_timestamps={
            "action": [i / fps for i in range(20)],
            schema.STATE_KEY: [-1 / fps, 0.0],
            schema.ENV_STATE_KEY: [-1 / fps, 0.0],
        },
    )
    first, final = ds[0], ds[len(ds) - 1]
    ok = (tuple(first["action"].shape) == (20, 3)
          and tuple(first[schema.STATE_KEY].shape) == (2, 4)
          and tuple(first[schema.ENV_STATE_KEY].shape) == (2, schema.ENV_STATE_DIM[mode])
          and bool(first[f"{schema.STATE_KEY}_is_pad"][0]) and not bool(first[f"{schema.STATE_KEY}_is_pad"][1])
          and final["action_is_pad"].tolist() == [False] + [True] * 19)
    stats = ds.meta.stats
    ok_stats = all(k in stats and {"mean", "std", "min", "max"} <= set(stats[k]) for k in schema.FEATURE_KEYS)
    record(f"LeRobot _synth_{mode}: delta_timestamps windows and meta.stats", ok and ok_stats,
           f"len={len(ds)} episodes={ds.meta.total_episodes} stats keys={sorted(stats[schema.ACTION_KEY])}")

n_fail = sum(1 for _, ok, _ in results if not ok)
print(f"\n{len(results) - n_fail}/{len(results)} checks passed")
raise SystemExit(1 if n_fail else 0)
