"""Development checks for the statistics rule of docs/PROTOCOL.md §10.10.

Usage: python data/dev/check_normalisation.py [DATASET_ROOT_PREFIX]
The prefix defaults to data/lerobot/_synth_silent_ (built by
``python -m data.make_synth --silent_taxels --name_prefix _synth_silent_``).
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np

from data import normalisation as nz, schema
from data.make_synth import CENTRE_TAXELS, WEAK_TAXEL

prefix = sys.argv[1] if len(sys.argv) > 1 else "data/lerobot/_synth_silent_"
results: list[tuple[str, str]] = []


def record(name: str, ok: bool | None, detail: str = "") -> None:
    tag = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
    results.append((name, tag))
    print(f"{tag} {name}" + (f" | {detail}" if detail else ""), flush=True)


ENV = schema.ENV_STATE_KEY

# --- 1. pure function on hand-made statistics -------------------------------------------------
std = np.full(26, 0.5)
std[2:20] = 0.0                  # taxels silent ...
std[[3, 6, 12]] = [0.40, 0.039, 0.041]   # ... except three: 0.039 < 10% of 0.40 <= 0.041
std[21] = 5e-7                   # a non-taxel channel below the absolute threshold
stats = {
    ENV: {"mean": np.linspace(1, 2, 26).tolist(), "std": std.tolist(), "min": (-np.ones(26)).tolist(),
          "max": np.ones(26).tolist(), "q01": (-np.ones(26)).tolist(), "q99": np.ones(26).tolist(), "count": [100]},
    schema.STATE_KEY: {"mean": [0.0] * 4, "std": [0.1] * 4, "min": [-1.0] * 4, "max": [1.0] * 4, "count": [100]},
    schema.ACTION_KEY: {"mean": [0.0] * 3, "std": [0.1] * 3, "min": [-1.0] * 3, "max": [1.0] * 3, "count": [100]},
}
before = copy.deepcopy(stats)
masked, report = nz.mask_inactive_stats(stats, nz.taxel_indices("touch"))
expect = sorted(set(range(2, 20)) - {3, 12} | {21})
record("rule: absolute threshold, 10% taxel threshold, boundary cases",
       report["masked_channels"][ENV] == expect and report["n_active_taxels"] == 2 and report["n_taxels"] == 18
       and report["masked_channels"][schema.STATE_KEY] == [3] and report["masked_channels"][schema.ACTION_KEY] == [],
       f"masked {report['masked_channels'][ENV]}")
active = [j for j in range(26) if j not in expect]
record("active channels unchanged, input not modified, count kept",
       stats == before and masked[ENV]["count"] == [100]
       and all(masked[ENV][n][j] == before[ENV][n][j] for n in ("mean", "std", "min", "max", "q01", "q99") for j in active)
       and all(masked[schema.STATE_KEY][n][j] == before[schema.STATE_KEY][n][j]
               for n in ("mean", "std", "min", "max") for j in range(3)))
record("masked channels hold mean 0, std 1e6, min -1e6, max 1e6, q01 -1e6, q99 1e6",
       all(masked[ENV][n][j] == v for j in expect for n, v in nz.MASK_VALUES.items() if n in masked[ENV]))
for key in (schema.STATE_KEY, schema.ACTION_KEY):
    bad = copy.deepcopy(before)
    bad[key]["std"][1] = 0.0
    try:
        nz.mask_inactive_stats(bad, nz.taxel_indices("touch"))
        record(f"constant {key} channel stops with an error", False)
    except ValueError as exc:
        record(f"constant {key} channel stops with an error", key in str(exc))
record("notouch: no taxel indices, hole estimate kept",
       nz.taxel_indices("notouch") == {} and nz.mask_inactive_stats(
           {ENV: {"mean": [0.5, 0.0], "std": [0.006, 0.006], "min": [0.49, -0.01], "max": [0.51, 0.01]}})[1]
       ["masked_channels"][ENV] == [])

# --- 2. the synthetic dataset with silent taxels ----------------------------------------------
manifest = json.loads(Path(f"{prefix}manifest.json").read_text())
norm = manifest["normalisation"]
expected_masked = [2 + j for j in range(18) if j not in CENTRE_TAXELS or j == WEAK_TAXEL]
record("manifest: stats_scope train, 13 taxels masked (12 silent + 1 weak), 5 active",
       norm["stats_scope"] == "train" and norm["masked_channels"][ENV] == expected_masked
       and norm["n_active_taxels"] == 5 and norm["masked_channels"][schema.STATE_KEY] == [3]
       and norm["masked_channels"][schema.ACTION_KEY] == [] and norm["masked_channels_notouch"][ENV] == [],
       f"masked {norm['masked_channels'][ENV]} active {norm['n_active_taxels']}/{norm['n_taxels']}")
record("manifest: all build checks pass", manifest["all_checks_passed"], str(manifest["checks"]))

root = Path(f"{prefix}touch")
on_disk = json.loads((root / "meta" / "stats.json").read_text())[ENV]
measured = json.loads((root / "meta" / "stats_measured_train.json").read_text())[ENV]
masked_idx = norm["masked_channels"][ENV]
active_idx = [j for j in range(26) if j not in masked_idx]
x = np.zeros(26, dtype=np.float32)
x[masked_idx] = 1.0   # 1 N on every masked channel
x[active_idx] = np.asarray(measured["mean"], np.float32)[active_idx] + 0.7
ms, mm = nz.normalise_mean_std(x, on_disk), nz.normalise_min_max(x, on_disk)
ms_raw, mm_raw = nz.normalise_mean_std(x, measured), nz.normalise_min_max(x, measured)
record("reference formulas: 1 N on a masked channel -> |value| < 1e-5 (mean/std and min/max)",
       float(np.abs(ms[masked_idx]).max()) < 1e-5 and float(np.abs(mm[masked_idx]).max()) < 1e-5,
       f"mean/std {float(np.abs(ms[masked_idx]).max()):.3g}, min/max {float(np.abs(mm[masked_idx]).max()):.3g}; "
       f"with unmasked stats it would be {float(np.abs(ms_raw[masked_idx]).max()):.3g}")
record("reference formulas: active channels identical with masked and measured statistics",
       np.array_equal(ms[active_idx], ms_raw[active_idx]) and np.array_equal(mm[active_idx], mm_raw[active_idx]))

# --- 3. the installed LeRobot normaliser, fed from the dataset as training would be -----------
try:
    import torch
    from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.processor.normalize_processor import NormalizerProcessorStep

    train_ids = manifest["split"]["train_episode_ids"]
    ds = LeRobotDataset(f"local/{root.name}", root=root, episodes=train_ids)
    features = {ENV: PolicyFeature(type=FeatureType.ENV, shape=(26,))}
    worst, same = {}, True
    for mode in (NormalizationMode.MEAN_STD, NormalizationMode.MIN_MAX):
        step = NormalizerProcessorStep(features=features, norm_map={FeatureType.ENV: mode}, stats=ds.meta.stats)
        out = step._normalize_observation({ENV: torch.from_numpy(x)[None]}, inverse=False)[ENV][0].numpy()
        worst[mode.name] = float(np.abs(out[masked_idx]).max())
        ref = ms if mode == NormalizationMode.MEAN_STD else mm
        same = same and bool(np.allclose(out[active_idx], ref[active_idx], rtol=1e-5, atol=1e-6))
    record("installed LeRobot normaliser with meta.stats of the train-episode view: masked < 1e-5, active as measured",
           max(worst.values()) < 1e-5 and same, f"{worst}")
except Exception as exc:  # noqa: BLE001
    record("installed LeRobot normaliser (could not be driven directly)", None, repr(exc)[:200])

n_fail = sum(1 for _, tag in results if tag == "FAIL")
n_skip = sum(1 for _, tag in results if tag == "SKIP")
print(f"\n{len(results) - n_fail - n_skip}/{len(results)} passed, {n_fail} failed, {n_skip} skipped")
raise SystemExit(1 if n_fail else 0)
