"""Development check of the non-scratch code path of ``policies.train`` without touching
``runs/act_*`` or ``results/``: the output roots are redirected into the scratch folder and
the data is the synthetic development dataset."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import policies.train as train

BASE = Path("runs/_scratch/act_dev/real_path_check")


def main() -> int:
    shutil.rmtree(BASE, ignore_errors=True)
    train.RUNS_DIR = BASE / "runs"
    train.RESULTS_TRAIN_DIR = BASE / "results_train"
    argv = [
        "--policy", "act", "--obs", "touch", "--seed", "1", "--steps", "20", "--threads", "1",
        "--dataset_root", "data/lerobot/_synth_touch",
    ]  # fmt: skip
    rc_first = train.main(argv)
    rc_second = train.main(argv)  # must refuse: the run directory exists
    run_dir = train.RUNS_DIR / "act_touch_s1"
    copied = train.RESULTS_TRAIN_DIR / "act_touch_s1.json"
    metrics = json.loads(copied.read_text()) if copied.is_file() else {}
    contract_keys = ["run", "policy", "obs", "seed", "steps", "wall_s", "final_train_loss", "val_loss", "framework"]
    missing = [k for k in contract_keys if k not in metrics]
    same = copied.is_file() and copied.read_text() == (run_dir / train.METRICS_FILENAME).read_text()
    ok = rc_first == 0 and rc_second == 2 and not missing and same and metrics.get("run") == "act_touch_s1"
    print(
        f"rc_first={rc_first} rc_second_without_overwrite={rc_second} missing_contract_keys={missing} "
        f"results_copy_identical={same} framework={metrics.get('framework')} "
        f"loss_terms={metrics.get('final_train_loss_terms')}"
    )
    print("RESULT", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
