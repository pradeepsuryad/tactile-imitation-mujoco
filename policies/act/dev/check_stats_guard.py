"""Development check of the constant-channel guard in ``policies.train``.

Uses a copy of the synthetic development dataset whose statistics file is edited so that
one taxel channel is constant (std = 0, min = max = 0), as happens for a taxel that never
fires in the demonstrations. Everything is written under ``runs/_scratch/``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import policies.train as train

SOURCE = Path("data/lerobot/_synth_touch")
BASE = Path("runs/_scratch/act_dev/stats_guard")
DOCTORED = BASE / "_dead_taxel_touch"
ENV = "observation.environment_state"
DEAD = 12  # taxel_right_01 in the docs/PROTOCOL.md §5 layout (2 hole + 9 left + index 1)


def make_doctored() -> None:
    shutil.rmtree(BASE, ignore_errors=True)
    BASE.mkdir(parents=True)
    shutil.copytree(SOURCE, DOCTORED)
    path = DOCTORED / "meta" / "stats.json"
    stats = json.loads(path.read_text())
    for field in stats[ENV]:
        if field != "count":
            stats[ENV][field][DEAD] = 0.0
    path.write_text(json.dumps(stats))


def main() -> int:
    checks: dict[str, bool] = {}

    # 1. Pure helper.
    clean = {"a": {"std": [1.0, 2.0], "min": [0.0, -1.0], "max": [1.0, 1.0]}}
    dead = {"a": {"std": [1.0, 0.0], "min": [0.0, 3.0], "max": [1.0, 3.0]}}
    checks["helper_clean_is_empty"] = train.find_degenerate_channels(clean, keys=("a",)) == []
    found = train.find_degenerate_channels(dead, keys=("a",), names={"a": ["x", "y"]})
    checks["helper_flags_channel_1"] = len(found) == 1 and found[0].startswith("a[1] (y)")
    print("helper output:", found)

    make_doctored()
    argv = ["--policy", "act", "--obs", "touch", "--seed", "0", "--steps", "20", "--threads", "1"]

    # 2. The launcher refuses the doctored dataset before creating anything.
    rc = train.main([*argv, "--dataset_root", DOCTORED.as_posix(), "--run_name", "_guard_refused"])
    checks["launcher_exits_3"] = rc == train.EXIT_DEGENERATE_STATS
    checks["no_run_dir_created"] = not train.resolve_run_dir("_guard_refused").exists()

    # 3. The check at the point of use sees the same statistics (what LeRobot hands the normaliser).
    split = train.load_episode_split(DOCTORED)
    run_dir = train.resolve_run_dir("_guard_point_of_use")
    shutil.rmtree(run_dir, ignore_errors=True)
    args = train.build_lerobot_args(
        train.load_policy_config_module("act").policy_cli_args(), DOCTORED, split.train, run_dir,
        "_guard_point_of_use", 5, 64, 0,
    )  # fmt: skip
    try:
        train.run_lerobot_training(args)
        checks["point_of_use_raises"] = False
    except train.DegenerateStatsError as exc:
        checks["point_of_use_raises"] = f"{ENV}[{DEAD}]" in str(exc)
        print("point of use:", str(exc)[:200])

    # 4. The override trains and records the channel.
    rc = train.main(
        [*argv, "--dataset_root", DOCTORED.as_posix(), "--run_name", "_guard_override", "--allow_degenerate_stats"]
    )
    metrics_path = train.resolve_run_dir("_guard_override") / train.METRICS_FILENAME
    recorded = json.loads(metrics_path.read_text()).get("degenerate_stat_channels") if metrics_path.is_file() else None
    checks["override_runs_and_records"] = rc == 0 and bool(recorded) and len(recorded) == 1
    print("override recorded:", recorded)

    # 5. The unmodified synthetic dataset still trains, with nothing flagged.
    rc = train.main([*argv, "--dataset_root", SOURCE.as_posix(), "--run_name", "_guard_clean"])
    metrics_path = train.resolve_run_dir("_guard_clean") / train.METRICS_FILENAME
    recorded = json.loads(metrics_path.read_text()).get("degenerate_stat_channels") if metrics_path.is_file() else None
    checks["clean_dataset_trains"] = rc == 0 and recorded == []

    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'} {name}")
    print("RESULT", "PASS" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
