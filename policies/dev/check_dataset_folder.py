"""Development check of the dataset-folder check in ``policies.train`` (project datasets only).

The project dataset root for ``touch`` is pointed, in this process only, at a scratch copy of a
dataset, and manifests in the scratch folder record the copy's folder hash. Then:
1. a manifest with a different hash makes the launcher exit 4 and create nothing;
2. a missing manifest makes the launcher exit 4 and create nothing;
3. the matching manifest trains a short scratch run, which records the hash in its metrics.

usage: python policies/dev/check_dataset_folder.py OUT_DIR SOURCE_DATASET RUN_PREFIX
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import policies.train as train
from data.build_datasets import folder_sha256


def main(argv: list[str]) -> int:
    out, source, prefix = Path(argv[0]), Path(argv[1]), argv[2]
    base = out / "folder_check"
    shutil.rmtree(base, ignore_errors=True)
    root = base / "tactile_touch"
    shutil.copytree(source, root)
    sha = folder_sha256(root)
    split = train.load_episode_split(source)
    manifest = {
        "datasets": {"touch": {"root": root.as_posix(), "folder_sha256": sha}},
        "split": {"train_episode_ids": list(split.train), "val_episode_ids": list(split.held_out)},
    }
    good, bad = base / "manifest_good.json", base / "manifest_bad.json"
    good.write_text(json.dumps(manifest))
    manifest["datasets"]["touch"]["folder_sha256"] = "0" * 64
    bad.write_text(json.dumps(manifest))
    train.DATASET_ROOTS = {**train.DATASET_ROOTS, "touch": root}

    argv_base = ["--policy", "act", "--obs", "touch", "--seed", "0", "--steps", "20", "--threads", "1", "--skip_val"]
    checks: dict[str, bool] = {"copy_counts_as_project_root": train.is_default_dataset_root(root)}
    for label, manifest_path in (("wrong_hash", bad), ("missing_manifest", base / "absent.json")):
        name = f"{prefix}_{label}"
        rc = train.main([*argv_base, "--run_name", name, "--manifest", manifest_path.as_posix()])
        checks[f"{label}_exits_4"] = rc == train.EXIT_DATASET_MISMATCH
        checks[f"{label}_creates_nothing"] = not train.resolve_run_dir(name).exists()
    name = f"{prefix}_match"
    rc = train.main([*argv_base, "--run_name", name, "--manifest", good.as_posix()])
    metrics_path = train.resolve_run_dir(name) / train.METRICS_FILENAME
    recorded = json.loads(metrics_path.read_text()).get("dataset_folder_check") if metrics_path.is_file() else None
    checks["match_trains"] = rc == 0
    checks["match_records_hash"] = bool(recorded) and recorded.get("checked") is True and recorded.get("folder_sha256") == sha
    print("recorded:", recorded)
    for label, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'} {label}")
    print("RESULT", "PASS" if all(checks.values()) else "FAIL")
    (base / "checks.json").write_text(json.dumps({"checks": checks, "recorded": recorded}, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
