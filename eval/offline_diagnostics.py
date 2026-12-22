"""Offline diagnostics of trained policies on the held-out demonstration episodes.

    python -m eval.offline_diagnostics                      # all 12 runs -> results/diagnostics/offline_diagnostics.json
    python -m eval.offline_diagnostics --runs act_notouch_s0 act_touch_s0

For each run, the policy is driven through `policies.infer.PolicyRunner` (the same wrapper the
evaluation uses) on the observations of the held-out episodes of its own dataset (teacher-forced:
the recorded observation at every frame, not the policy's own rollout). Two numbers per run:

* **R² of the predicted action against the clean label**, per axis (x, y, z):
  1 - MSE(prediction, label) / MSE(label mean, label), with the label mean taken over every frame
  of the dataset. R² near 0 means the prediction explains none of the label's variance on that axis.
* **Response to the hole estimate**: every held-out episode is run a second time with the hole
  estimate's x moved by +`shift_mm`. The change of the commanded dx, summed over the first
  `sens_steps` frames (the approach), is averaged over episodes and reported in mm. A policy that
  follows the estimate moves by about `shift_mm`; a policy that ignores it moves by about 0.

The runner is reset with a fixed seed before every pass, so Diffusion Policy's sampling noise is
the same in the shifted and unshifted passes. The training loss and held-out validation loss from
results/train/<run>.json are copied next to the diagnostics for comparison. Nothing is trained,
and no evaluation episode or evaluation seed is used. CPU only.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
GRID = [f"{p}_{o}_s{s}" for p in ("act", "diffusion") for o in ("touch", "notouch") for s in (0, 1, 2)]
RESET_SEED = 123


def _obs_mode(run: str) -> str:
    return "touch" if "_touch_" in run else "notouch"


def load_held_out(dataset_root: Path) -> tuple[list[dict], np.ndarray, list[int]]:
    """Held-out episodes as arrays, plus every label in the dataset (for the R² baseline)."""
    import pandas as pd

    files = sorted((dataset_root / "data").glob("chunk-*/*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    split = json.loads((dataset_root / "meta" / "split.json").read_text(encoding="utf-8"))
    ids = list(split["val_episode_ids"])
    eps = []
    for ep in ids:
        e = df[df.episode_index == ep].sort_values("frame_index")
        eps.append({"episode_index": int(ep),
                    "state": np.stack(e["observation.state"].values).astype(np.float32),
                    "env": np.stack(e["observation.environment_state"].values).astype(np.float32),
                    "action": np.stack(e["action"].values).astype(np.float32)})
    return eps, np.stack(df["action"].values).astype(np.float64), ids


def _predict(runner, ep: dict, obs_mode: str, shift_m: float) -> np.ndarray:
    runner.reset(seed=RESET_SEED)
    out = []
    for t in range(len(ep["state"])):
        env = ep["env"][t].copy()
        env[0] += shift_m
        o = {"state": ep["state"][t], "hole_estimate": env[:2]}
        if obs_mode == "touch":
            o["touch_taxels"] = env[2:20]
            o["wrist_ft"] = env[20:26]
        out.append(np.asarray(runner.act(o), dtype=np.float64).reshape(-1))
    return np.stack(out)


def diagnose(run: str, runs_dir: Path, data_dir: Path, results_dir: Path, shift_mm: float, sens_steps: int) -> dict:
    from policies.infer import PolicyRunner

    obs_mode = _obs_mode(run)
    root = data_dir / "lerobot" / f"tactile_{obs_mode}"
    eps, all_labels, ids = load_held_out(root)
    label_mean = all_labels.mean(0)
    runner = PolicyRunner(str(runs_dir / run), obs_mode, device="cpu", num_threads=1)
    t0 = time.time()
    mse, base, sens = [], [], []
    for ep in eps:
        p0 = _predict(runner, ep, obs_mode, 0.0)
        p1 = _predict(runner, ep, obs_mode, shift_mm / 1000.0)
        a = ep["action"].astype(np.float64)
        mse.append(((p0 - a) ** 2).mean(0))
        base.append(((a - label_mean) ** 2).mean(0))
        sens.append(float((p1[:sens_steps, 0] - p0[:sens_steps, 0]).sum()))
    mse_d, base_d = np.mean(mse, 0), np.mean(base, 0)
    tr_path = results_dir / "train" / f"{run}.json"
    tr = json.loads(tr_path.read_text(encoding="utf-8")) if tr_path.exists() else {}
    terms = tr.get("final_train_loss_terms") or {}
    return {
        "run": run, "policy": run.split("_")[0], "obs": obs_mode, "seed": int(run.rsplit("_s", 1)[1]),
        "dataset_root": root.relative_to(REPO_ROOT).as_posix(),
        "held_out_episodes": len(ids), "held_out_frames": int(sum(len(e["state"]) for e in eps)),
        "mse_per_axis": mse_d.tolist(), "mse_label_mean_baseline_per_axis": base_d.tolist(),
        "r2_per_axis": (1.0 - mse_d / base_d).tolist(),
        "r2_xy_mean": float(np.mean(1.0 - mse_d[:2] / base_d[:2])),
        "hole_x_shift_mm": shift_mm, "sens_steps": sens_steps,
        "dx_change_sum_mm": float(np.mean(sens) * 1000.0),
        "final_train_loss": tr.get("final_train_loss"), "final_train_l1": terms.get("l1_loss"),
        "val_loss": tr.get("val_loss"), "train_metrics_file": tr_path.relative_to(REPO_ROOT).as_posix(),
        "wall_s": round(time.time() - t0, 1),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=None, help="run names (default: the 12-run grid)")
    ap.add_argument("--runs_dir", default=str(REPO_ROOT / "runs"))
    ap.add_argument("--data_dir", default=str(REPO_ROOT / "data"))
    ap.add_argument("--results_dir", default=str(REPO_ROOT / "results"))
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "diagnostics" / "offline_diagnostics.json"))
    ap.add_argument("--shift_mm", type=float, default=5.0)
    ap.add_argument("--sens_steps", type=int, default=40)
    args = ap.parse_args(argv)

    import torch
    torch.set_num_threads(1)
    runs = args.runs or GRID
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in runs:
        row = diagnose(run, Path(args.runs_dir), Path(args.data_dir), Path(args.results_dir), args.shift_mm, args.sens_steps)
        rows.append(row)
        print(f"{run}: R2 x/y/z = " + " / ".join(f"{v:.3f}" for v in row["r2_per_axis"])
              + f"  dx change for +{args.shift_mm:g} mm hole x = {row['dx_change_sum_mm']:+.3f} mm  ({row['wall_s']} s)", flush=True)
    doc = {"generated_by": "python -m eval.offline_diagnostics", "method": (
        "PolicyRunner on the held-out episodes of each run's dataset, teacher-forced observations; R2 against the clean "
        "action labels (baseline: mean label over all frames); response = mean over episodes of the summed change of the "
        f"commanded dx over the first {args.sens_steps} frames when the hole estimate x is moved by +{args.shift_mm:g} mm"),
        "reset_seed": RESET_SEED, "runs": rows}
    out_path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
