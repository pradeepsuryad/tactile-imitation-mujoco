"""Development check: planted leaks are caught, and a dataset folder's hash survives loading.

    python data/dev/check_leak_and_hash.py RAW_DIR DATASET_ROOT MANIFEST

Plants scaled, offset, swapped and single-frame copies of the true hole position into a copy of
the columns read back from a written dataset, and runs the builder's leak check on each. The
true position comes from the simulator (data.audit), as in a real build; nothing is written.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from data import audit, build_datasets as bd, schema


def main() -> int:
    raw_dir, root, manifest_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    episodes, _ = bd.load_raw_dir(raw_dir, sigma_mm=2.0)
    audit.attach_truth_from_env(episodes)
    columns = bd.read_lerobot_columns(root)
    ep_index = np.asarray(columns["episode_index"])
    frame_index = np.asarray(columns["frame_index"])
    truth = np.stack([ep.true_hole_xy for ep in episodes])
    est = np.asarray(columns[schema.ENV_STATE_KEY], dtype=np.float64)
    first = {i: np.flatnonzero(ep_index == i)[0] for i in range(len(episodes))}
    row_truth = truth[ep_index]

    def planted(key: str, col: int, values: np.ndarray, rows: np.ndarray | None = None) -> dict:
        cols = {k: np.array(v, copy=True) for k, v in columns.items()}
        arr = cols[key].astype(np.float64)
        if rows is None:
            arr[:, col] = values
        else:
            arr[rows, col] = values[rows]
        cols[key] = arr.astype(np.float32)
        return bd.leak_check(episodes, cols)

    e0 = np.stack([est[first[i], :2] for i in range(len(episodes))])[ep_index]
    frame0 = frame_index == 0
    cases = {
        "unmodified": None,
        "x in mm, taxel column 5": (schema.ENV_STATE_KEY, 5, row_truth[:, 0] * 1e3, None),
        "x - 0.4 (arbitrary offset), wrist column 22": (schema.ENV_STATE_KEY, 22, row_truth[:, 0] - 0.4, None),
        "-2 x + 0.3, taxel column 9": (schema.ENV_STATE_KEY, 9, -2.0 * row_truth[:, 0] + 0.3, None),
        "y in x's hole column (swap)": (schema.ENV_STATE_KEY, 0, row_truth[:, 1], None),
        "estimate error x scaled, action dz frame 0": (
            schema.ACTION_KEY, 2, 0.15 * (e0[:, 0] - row_truth[:, 0]), frame0),
        "x + 1 mm noise, state gripper column": (
            schema.STATE_KEY, 3, row_truth[:, 0] + np.random.default_rng(0).normal(0, 1e-3, len(row_truth)), None),
    }
    results = {}
    for name, case in cases.items():
        report = bd.leak_check(episodes, columns) if case is None else planted(*case)
        results[name] = {"passed": report["passed"], "n_leaks": report["n_leaks"],
                         "smallest_ratio": report["regression"].get("smallest_residual_ratio", {}).get("ratio"),
                         "noise_plausible": report["estimate_noise"].get("plausible")}
        print(f"{name:45s} passed={report['passed']!s:5s} n_leaks={report['n_leaks']:3d} "
              f"smallest_ratio={results[name]['smallest_ratio']:.3g} noise_plausible={results[name]['noise_plausible']}")
    caught = all(not r["passed"] for n, r in results.items() if n != "unmodified")
    clean = results["unmodified"]["passed"]

    # Hash, load with the dataset class (as training does), hash again.
    before = bd.folder_sha256(root)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    manifest = json.loads(manifest_path.read_text())
    ds = LeRobotDataset(f"local/{root.name}", root=root, episodes=manifest["split"]["train_episode_ids"])
    _ = ds[0]
    after = bd.folder_sha256(root)
    ok, reason = bd.folder_matches_manifest(root, manifest_path)
    print(f"hash unchanged by loading: {before == after}; folder matches manifest: {ok} ({reason})")
    print(f"ALL: planted leaks caught={caught}, clean data passes={clean}")
    return 0 if (caught and clean and before == after and ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
