"""Print the main fields of a dataset manifest: counts, split, hashes, statistics, leak and load checks."""
from __future__ import annotations

import json
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "data/manifest.json")
m = json.loads(path.read_text())
print("manifest:", path.as_posix())
print("format:", m["format"], "| lerobot:", m["lerobot_version"], "| synthetic:", m["synthetic"])
print("counts:", {k: v for k, v in m["counts"].items() if k != "rejected"})
s = m["split"]
print("split: train", s["n_train_episodes"], "eps /", s["train_frames"], "frames; held-out", s["n_val_episodes"],
      "eps /", s["val_frames"], "frames; val ids", s["val_episode_ids"])
print("episode_list_sha256:", m["episode_list_sha256"])
for mode, v in m["datasets"].items():
    print(f"[{mode}] root={v['root']} episodes={v['n_episodes']} frames={v['n_frames']} shapes={v['feature_shapes']}")
    print("   layout_sha256", v["layout_sha256"][:16], "shared_content_sha256", v["shared_content_sha256"][:16])
    print("   stats:", {k: v["stats_check"][k] for k in ("ok", "problems", "masked_channel_names", "min_std")})
    print("   active stats vs recomputed (train frames):", v["stats_check"]["max_abs_diff_active_vs_recomputed"])
    lc = v["leak_check"]
    print("   leak:", {k: lc[k] for k in ("episodes_with_truth_checked", "episodes_without_truth", "n_leaks",
                                          "min_gap_to_truth_m", "passed")})
    ld = v["load_check"]
    print("   load:", ld["batch_shapes"], ld["batch_dtypes"], "train frames via episodes=",
          ld.get("n_train_frames_via_episodes_arg"), "task=", ld["task"])
    print("   batch keys:", ld["batch_keys"])
n = m["normalisation"]
print("normalisation: scope", n["stats_scope"], "| frames", n["stats_frames"], "| active taxels", n["n_active_taxels"],
      "of", n["n_taxels"], "| masked", n["masked_channels"])
print("checks:", m["checks"])
print("all_checks_passed:", m["all_checks_passed"])
