"""Write SYNTHETIC inputs for developing the report code (docs/PROTOCOL.md §10.7).

Everything goes under analysis/fixtures/ and every file carries a `synthetic` marker. These
numbers are random draws. They say nothing about the task and must never be copied into
results/, README.md, docs/ or media/. `analysis.make_report` refuses to do so.

Usage: python -m analysis.make_fixtures
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

from analysis import extra_stats as xs

FIXTURES = Path(__file__).resolve().parent / "fixtures"
MARK = "SYNTHETIC FIXTURE - not results"
POLICIES = ("act", "diffusion")
OBS_MODES = ("touch", "notouch")
SIGMAS = (2, 4)
SEEDS = (0, 1, 2)
EVAL_SEEDS = [10_000 + i for i in range(50)]
FAILS = ("no_contact", "stuck_on_surface", "jammed", "timeout_searching", "diverged")
# Arbitrary success probabilities, chosen only so that every plot branch is exercised.
# Diffusion at sigma 4 is 0% in both arms so that the "uninformative" reading is exercised.
P_SUCCESS = {("act", "touch", 2): 0.80, ("act", "notouch", 2): 0.45, ("diffusion", "touch", 2): 0.60,
             ("diffusion", "notouch", 2): 0.62, ("act", "touch", 4): 0.45, ("act", "notouch", 4): 0.25,
             ("diffusion", "touch", 4): 0.0, ("diffusion", "notouch", 4): 0.0}


def _cli_args(policy: str) -> list[str]:
    try:
        mod = __import__(f"policies.{policy}.config", fromlist=["policy_cli_args"])
        return list(mod.policy_cli_args())
    except Exception:
        return ["--policy.dim_model=1", "--policy.n_heads=1", "--policy.dim_feedforward=1"] if policy == "act" \
            else ["--policy.down_dims=[1,2,3]"]


def wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(max(0.0, mid - half)), float(min(1.0, mid + half))]


SUSTAINED_RNG = np.random.default_rng(1)   # separate stream: the other fixture draws do not change


def episode(rng, run, policy, obs, seed, sigma, eval_seed, p) -> dict:
    ok = bool(rng.random() < p)
    steps = int(rng.integers(90, 260)) if ok else 300
    mode = "none" if ok else str(rng.choice(FAILS, p=[0.05, 0.25, 0.2, 0.45, 0.05]))
    peak = float(rng.gamma(6.0, 4.0 if obs == "touch" else 5.0))
    return {"run": run, "policy": policy, "obs": obs, "seed": seed, "sigma_mm": sigma, "eval_seed": eval_seed,
            "success": ok, "steps": steps, "time_s": steps / 20, "insertion_depth_m": float(0.016 + 0.01 * rng.random()) if ok else float(0.004 * rng.random()),
            "peak_wrist_force_n": peak, "force_violation": bool(peak > 60.0), "contact_made": mode != "no_contact",
            "failure_mode": mode, "synthetic": True, **sustained(peak)}


def sustained(peak: float) -> dict:
    """docs/PROTOCOL.md §10.24 fields: a sustained peak at most the single-step peak."""
    s = float(peak * SUSTAINED_RNG.uniform(0.3, 1.0))
    return {"sustained_peak_wrist_force_n": s, "force_violation_sustained": bool(s > 60.0)}


def trace(rng, eval_seed: int, ok: bool, steps: int) -> dict:
    true_xy = np.array([0.50, 0.0]) + rng.uniform(-0.01, 0.01, 2)
    est = true_xy + rng.normal(0, 0.002, 2)
    t = np.arange(steps + 1)
    n_app = min(30, steps // 3)
    theta = 0.35 * np.clip(t - n_app, 0, None)
    radius = 0.0004 * np.sqrt(np.clip(t - n_app, 0, None))
    xy = est + np.c_[radius * np.cos(theta), radius * np.sin(theta)]
    if ok:
        k = max(steps - 25, n_app + 1)
        blend = np.clip((t - k) / 10.0, 0, 1)[:, None]
        xy = (1 - blend) * xy + blend * true_xy
    depth = np.where(t < n_app, -0.03 * (1 - t / max(n_app, 1)), 0.0)
    if ok:
        depth = np.where(t > steps - 15, 0.018 * np.clip((t - (steps - 15)) / 15.0, 0, 1), depth)
    z = 0.10 - depth
    return {"ee_xyz": np.c_[xy, z].astype(np.float32), "depth_m": depth.astype(np.float32),
            "wrist_force_n": np.abs(rng.normal(8, 4, steps)).astype(np.float32),
            "hole_estimate": est.astype(np.float32), "true_hole_xy": true_xy.astype(np.float32),
            "eval_seed": eval_seed, "success": ok, "steps": steps, "synthetic": True, "matches_eval_record": True}


COLAB_RNG = np.random.default_rng(2)


def colab_fields(run: str) -> dict:
    """Colab-style provenance (docs/PROTOCOL.md §10.22, §10.27) as policies/train.py writes it; synthetic values."""
    n_resumes = int(COLAB_RNG.integers(0, 3))
    return {"device": "cuda", "gpu_name": "SYNTHETIC-GPU", "torch_version": "2.14.1+cu126", "cuda_version": "12.6",
            "cudnn_version": 91002, "lerobot_version": "0.7.0", "n_resumes": n_resumes,
            "steps_per_s": float(COLAB_RNG.uniform(20, 40)), "wall_s_all_sessions": float(COLAB_RNG.uniform(2000, 4000)),
            "sessions": [{"resumed": i > 0, "device": "cuda", "fast_data": True} for i in range(n_resumes + 1)],
            "fast_data": True, "fast_data_proof": "results/proofs/fastdata_proof.json"}


def main() -> None:
    rng = np.random.default_rng(0)
    res = FIXTURES / "results"
    (res / "eval").mkdir(parents=True, exist_ok=True)
    (res / "train").mkdir(parents=True, exist_ok=True)
    (FIXTURES / "data" / "raw").mkdir(parents=True, exist_ok=True)
    (FIXTURES / "traces").mkdir(parents=True, exist_ok=True)
    for old in list((res / "eval").glob("*.jsonl")) + list((res / "train").glob("*.json")) + list((FIXTURES / "traces").glob("*.npz")):
        old.unlink()

    records: dict[tuple, list[dict]] = {}
    for policy in POLICIES:
        for obs in OBS_MODES:
            for seed in SEEDS:
                run = f"{policy}_{obs}_s{seed}"
                for sigma in SIGMAS:
                    rows = [episode(rng, run, policy, obs, seed, sigma, es, P_SUCCESS[(policy, obs, sigma)]) for es in EVAL_SEEDS]
                    records.setdefault((policy, obs, sigma), []).extend(rows)
                    with open(res / "eval" / f"{run}_sigma{sigma}.jsonl", "w", encoding="utf-8") as fh:
                        fh.writelines(json.dumps(r) + "\n" for r in rows)
                with open(res / "train" / f"{run}.json", "w", encoding="utf-8") as fh:
                    json.dump({"run": run, "policy": policy, "obs": obs, "seed": seed,
                               "steps": 4000 if policy == "act" else 3000, "wall_s": float(rng.uniform(500, 700)),
                               "final_train_loss": float(rng.uniform(0.02, 0.2)), "val_loss": float(rng.uniform(0.03, 0.25)),
                               "framework": "synthetic-fixture", "synthetic": True,
                               "policy_cli_args": _cli_args(policy), **colab_fields(run)}, fh, indent=1)

    expert_summary = []
    for sigma in SIGMAS:
        rows = [episode(rng, "expert", "expert", "touch", 0, sigma, es, 0.95 if sigma == 2 else 0.85) for es in EVAL_SEEDS]
        with open(res / "eval" / f"expert_sigma{sigma}.jsonl", "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rows)
        expert_summary.append({"sigma_mm": sigma, "success_rate": float(np.mean([r["success"] for r in rows]))})

    conditions, comparisons = [], []
    for (policy, obs, sigma), rows in records.items():
        ok = np.array([r["success"] for r in rows])
        times = [r["time_s"] for r in rows if r["success"]]
        modes: dict[str, int] = {}
        for r in rows:
            if r["failure_mode"] != "none":
                modes[r["failure_mode"]] = modes.get(r["failure_mode"], 0) + 1
        conditions.append({"policy": policy, "obs": obs, "sigma_mm": sigma, "success_rate": float(ok.mean()),
                           "success_ci95": wilson(int(ok.sum()), len(ok)), "n_episodes": len(ok),
                           "per_seed_success": [float(np.mean([r["success"] for r in rows if r["seed"] == s])) for s in SEEDS],
                           "median_time_s_success": float(np.median(times)) if times else None,
                           "mean_peak_force_n": float(np.mean([r["peak_wrist_force_n"] for r in rows])),
                           "force_violation_rate": float(np.mean([r["force_violation"] for r in rows])),
                           "failure_modes": modes, **xs.condition_extras(rows, 15.0),
                           "mean_sustained_peak_force_n": float(np.mean([r["sustained_peak_wrist_force_n"] for r in rows])),
                           "force_violation_sustained_rate": float(np.mean([r["force_violation_sustained"] for r in rows]))})
    for policy in POLICIES:
        for sigma in SIGMAS:
            key = lambda r: (r["seed"], r["eval_seed"])  # noqa: E731
            a = {key(r): r["success"] for r in records[(policy, "touch", sigma)]}
            b = {key(r): r["success"] for r in records[(policy, "notouch", sigma)]}
            # per eval seed: mean over training seeds of (touch - notouch); resample eval seeds
            diff = np.array([np.mean([float(a[(s, es)]) - float(b[(s, es)]) for s in SEEDS]) for es in EVAL_SEEDS])
            idx = rng.integers(0, len(diff), size=(10_000, len(diff)))
            boot = diff[idx].mean(axis=1)
            n10 = sum(a[k] and not b[k] for k in a)
            n01 = sum(b[k] and not a[k] for k in a)
            p = float(stats.binomtest(n10, n10 + n01, 0.5).pvalue) if n10 + n01 else 1.0
            comparisons.append({"policy": policy, "sigma_mm": sigma, "touch_minus_notouch": float(diff.mean()),
                                "paired_bootstrap_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                                "mcnemar_p": p, **xs.comparison_extras(records[(policy, "touch", sigma)],
                                                                         records[(policy, "notouch", sigma)])})
    for cmp, adj in zip(comparisons, xs.holm_adjust([x["signflip_p"] for x in comparisons])):
        cmp["signflip_p_holm"] = adj
    with open(res / "summary.json", "w", encoding="utf-8") as fh:
        json.dump({"generated_at": "1970-01-01T00:00:00Z", "protocol": MARK, "synthetic": True,
                   "conditions": conditions, "comparisons": comparisons, "expert": expert_summary,
                   "eval_seeds_by_sigma": {str(s): EVAL_SEEDS for s in SIGMAS},
                   "eval_environment": {"device": "cpu", "platform": "Linux-SYNTHETIC-microsoft-standard-WSL2", "wsl": True,
                                        "python_version": "3.12.3", "torch_version": "2.15.0+cpu",
                                        "lerobot_version": "0.7.0", "mujoco_version": "4.1.0", "numpy_version": "2.2.6"}},
                  fh, indent=1)
    with open(res / "train" / "colab_import.json", "w", encoding="utf-8") as fh:
        json.dump({"synthetic": True, "imported_at": "1970-01-01T00:00:00Z", "all_hashes_ok": True,
                   "runs": [{"run": f"{p}_{o}_s{s}", "hashes_ok": True} for p in POLICIES for o in OBS_MODES for s in SEEDS]},
                  fh, indent=1)
    (res / "sim").mkdir(parents=True, exist_ok=True)
    with open(res / "sim" / "gripper_decision.json", "w", encoding="utf-8") as fh:
        json.dump({"synthetic": True, "adopted": False, "decision": "frozen"}, fh, indent=1)

    with open(FIXTURES / "data" / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump({"synthetic": True, "format": "lerobot", "lerobot_version": "0.0.0-fixture", "action_label": "clean",
                   "counts": {"generated": 240, "successful": 221, "used": 221},
                   "split": {"train": list(range(199)), "heldout": list(range(199, 221))},
                   "features": {"touch": {"observation.state": [4], "observation.environment_state": [26], "action": [3]},
                                "notouch": {"observation.state": [4], "observation.environment_state": [2], "action": [3]}},
                   "normalisation": {"stats_scope": "train", "n_taxels": 18, "n_active_taxels": 16,
                                     "masked_channel_names": ["observation.state[3]", "observation.environment_state[5]",
                                                              "observation.environment_state[14]"]}}, fh, indent=1)
    with open(FIXTURES / "data" / "raw" / "summary.json", "w", encoding="utf-8") as fh:
        json.dump({"synthetic": True, "n_episodes": 240, "n": 240, "n_success": 221, "sigma_mm": 2, "action_noise_mm": 0.3,
                   "expert_params": {"contact_fz_n": 3.0, "contact_taxel_delta_n": 0.3, "search_force_target_n": 4.0,
                                     "ft_lever_m": 0.15, "search_force_free_n": 0.8, "insert_force_soft_n": 10.0,
                                     "insert_force_hard_n": 20.0, "contact_taxel_cue": False, "peg_lost_pad_drop_n": 30.0}},
                  fh, indent=1)
    # synthetic stand-ins for template sources that may not exist yet during development
    with open(FIXTURES / "data" / "constants.json", "w", encoding="utf-8") as fh:
        json.dump({"synthetic": True, "PAD_LAYOUT": "dome3", "TAXEL_RANGE_N": 70.0, "WRIST_FORCE_RANGE_N": 150.0,
                   "WRIST_TORQUE_RANGE_NM": 15.0, "CONTROLLER_FORCE_LIMIT_N": 40.0}, fh, indent=1)
    with open(FIXTURES / "data" / "acceptance_results.json", "w", encoding="utf-8") as fh:
        json.dump({"synthetic": True, "contact_speed": [{"final_force_n": 41.0}, {"final_force_n": 65.0}]}, fh, indent=1)

    # traces: six paired eval seeds for training seed 0 at sigma 2, plus one expert episode
    for policy in POLICIES:
        for obs in OBS_MODES:
            run = f"{policy}_{obs}_s0"
            for rec in records[(policy, obs, 2)]:
                if rec["seed"] == 0 and rec["eval_seed"] in EVAL_SEEDS[:6]:
                    trng = np.random.default_rng(rec["eval_seed"])          # same hole for touch and notouch
                    d = trace(trng, rec["eval_seed"], rec["success"], rec["steps"])
                    np.savez_compressed(FIXTURES / "traces" / f"{run}_sigma2_e{rec['eval_seed']}.npz",
                                        policy=policy, obs=obs, run=run, seed=0, sigma_mm=2.0, kind="policy", **d)
    d = trace(np.random.default_rng(EVAL_SEEDS[0]), EVAL_SEEDS[0], True, 140)
    np.savez_compressed(FIXTURES / "traces" / f"expert_sigma2_e{EVAL_SEEDS[0]}.npz",
                        policy="expert", obs="touch", run="expert", seed=0, sigma_mm=2.0, kind="expert", **d)
    (FIXTURES / "README.txt").write_text(
        "SYNTHETIC development inputs for the report code. Random numbers, not results.\n"
        "Regenerate with: python -m analysis.make_fixtures\n"
        "analysis.make_report refuses to write README.md, docs/ or media/ from these files.\n", encoding="utf-8")
    print(f"wrote synthetic fixtures under {FIXTURES}")


if __name__ == "__main__":
    main()
