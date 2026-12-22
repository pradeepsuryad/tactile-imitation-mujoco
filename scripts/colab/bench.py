"""Colab throughput benchmark: steps/s for ACT and Diffusion Policy (touch variant).

Usage (on Colab, inside the extracted bundle)::

    python scripts/colab/bench.py --out /content/drive/MyDrive/tactile-il/bench.json

Local code test::

    python scripts/colab/bench.py --device cpu --steps 20 --concurrency 1 --num_workers 0 \
        --dataset_root_touch data/lerobot/_synth_touch --out runs/_scratch/.../bench_cpu.json

For every policy, concurrency K in ``--concurrency`` (default 1,2,4,6) and data-loader
workers W in ``--num_workers`` (default 0,2,4), K identical short scratch runs (names start
with ``_``, so nothing is written to ``results/``) train side by side, and each run's own
``steps_per_s`` (warm-up excluded, measured by ``policies.train``) is read back.

From the measurements it estimates the wall time of the full grid (6 runs per policy at the
queue's step counts) for each (K, W), recommends the (K, W) with the shortest estimate whose
cost fits within half the compute-unit budget (docs/PROTOCOL.md §10.26), and states whether the
target step count fits the budget. If it does not, it gives the largest multiple of 10,000
steps that does (§10.22). The benchmark measures speed only; no training result is read.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import KEY_PACKAGES, REPO_ROOT, atomic_write_json, package_versions, utc_now  # noqa: E402
from run_queue import gpu_info  # noqa: E402

RUNS_PER_POLICY = 6  # 2 obs x 3 seeds (docs/PROTOCOL.md §6)


def _ints(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


class GpuSampler(threading.Thread):
    """Peak GPU memory and mean utilisation while a configuration runs."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.peak_mib = 0.0
        self.util: list[float] = []
        self._halt = threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            info = gpu_info()
            if info.get("memory_used_mib") is not None:
                self.peak_mib = max(self.peak_mib, info["memory_used_mib"])
                self.util.append(info.get("utilization_pct") or 0.0)
            self._halt.wait(2.0)

    def stop(self) -> dict[str, Any]:
        self._halt.set()
        self.join(timeout=10)
        return {"peak_memory_used_mib": self.peak_mib or None,
                "mean_utilization_pct": (sum(self.util) / len(self.util)) if self.util else None}


def run_config(repo: Path, policy: str, k: int, w: int, args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    names = [f"_bench_{policy}_k{k}_w{w}_i{i}" for i in range(k)]
    threads = args.threads or max(1, (os.cpu_count() or 1) // k)
    procs = []
    sampler = GpuSampler()
    sampler.start()
    t0 = time.time()
    for i, name in enumerate(names):
        cmd = [sys.executable, "-m", "policies.train", "--policy", policy, "--obs", "touch", "--seed", str(i),
               "--steps", str(args.steps), "--threads", str(threads), "--device", args.device,
               "--num_workers", str(w), "--run_name", name, "--skip_val"]
        if args.dataset_root_touch:
            cmd += ["--dataset_root", args.dataset_root_touch]
        if args.fast_data:
            cmd += ["--fast_data"]
        log = open(log_dir / f"{name}.log", "w", encoding="utf-8")
        env = {**os.environ, "PYTHONPATH": str(repo), "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1",
               "TQDM_MININTERVAL": "30"}
        procs.append((name, subprocess.Popen(cmd, cwd=repo, stdout=log, stderr=subprocess.STDOUT, env=env), log))
    per_run = []
    for name, proc, log in procs:
        code = proc.wait()
        log.close()
        metrics_path = repo / "runs" / "_scratch" / name / "train_metrics.json"
        m = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {}
        per_run.append({"run": name, "exit_code": code, "steps_per_s": m.get("steps_per_s"),
                        "startup_s": m.get("startup_s"), "wall_s": m.get("wall_s"), "gpu_name": m.get("gpu_name"),
                        "steps": m.get("steps")})
        if not args.keep_runs:
            shutil.rmtree(repo / "runs" / "_scratch" / name, ignore_errors=True)
    gpu = sampler.stop()
    ok = all(r["exit_code"] == 0 and r["steps_per_s"] for r in per_run)
    sps = [r["steps_per_s"] for r in per_run if r["steps_per_s"]]
    return {
        "policy": policy, "concurrency": k, "num_workers": w, "threads_per_run": threads, "ok": ok,
        "wall_s": time.time() - t0, "per_run": per_run,
        "mean_steps_per_s_per_run": (sum(sps) / len(sps)) if sps else None,
        "min_steps_per_s_per_run": min(sps) if sps else None,
        "aggregate_steps_per_s": sum(sps) if ok else None,
        "mean_startup_s": (sum(r["startup_s"] or 0 for r in per_run) / len(per_run)) if per_run else None,
        **gpu,
    }


def estimate_grid(measure: dict[str, dict], steps: dict[str, int], overhead: float) -> dict[str, Any] | None:
    """Estimated wall time of the 12 runs at one (K, W): each policy's 6 runs pass through K
    slots at the slowest measured per-run speed, plus per-run start-up, times ``overhead``."""
    total_s = 0.0
    detail = {}
    for policy, m in measure.items():
        if not m or not m["ok"]:
            return None
        k = m["concurrency"]
        waves = math.ceil(RUNS_PER_POLICY / k)
        train_s = waves * steps[policy] / m["min_steps_per_s_per_run"]
        start_s = waves * (m["mean_startup_s"] or 0.0)
        detail[policy] = {"waves": waves, "train_s": train_s, "startup_s": start_s}
        total_s += train_s + start_s
    total_s *= overhead
    return {"total_wall_s": total_s, "total_wall_h": total_s / 3600, "per_policy": detail}


def largest_fitting_steps(measure: dict[str, dict], target: dict[str, int], hours_cap: float,
                          overhead: float) -> int | None:
    """Largest multiple of 10,000 (at most the target, same for both policies) that fits."""
    top = min(target.values())
    for s in range(top - top % 10_000, 0, -10_000):
        est = estimate_grid(measure, {p: s for p in target}, overhead)
        if est and est["total_wall_h"] <= hours_cap:
            return s
    return None


def recommend(results: list[dict], steps: dict[str, int], budget_cu: float, cu_per_hour: float,
              overhead: float) -> dict[str, Any]:
    by = {(r["policy"], r["concurrency"], r["num_workers"]): r for r in results}
    options = []
    for k, w in sorted({(r["concurrency"], r["num_workers"]) for r in results}):
        measure = {p: by.get((p, k, w)) for p in steps}
        est = estimate_grid(measure, steps, overhead)
        if est is None:
            options.append({"concurrency": k, "num_workers": w, "ok": False})
            continue
        cu = est["total_wall_h"] * cu_per_hour
        options.append({"concurrency": k, "num_workers": w, "ok": True, **est, "estimated_cu": cu,
                        "fits_budget": cu <= budget_cu, "fits_half_budget": cu <= budget_cu / 2})
    good = [o for o in options if o["ok"] and o["fits_half_budget"]] or [o for o in options if o["ok"]
                                                                          and o["fits_budget"]]
    best = min(good, key=lambda o: o["total_wall_s"]) if good else None
    out: dict[str, Any] = {"options": options, "steps": steps, "budget_cu": budget_cu, "cu_per_hour": cu_per_hour,
                           "overhead_factor": overhead, "rule": "shortest estimated wall time whose cost fits within "
                           "half the budget (docs/PROTOCOL.md §10.26); if none, within the whole budget"}
    if best:
        out.update(recommended_concurrency=best["concurrency"], recommended_num_workers=best["num_workers"],
                   estimated_total_wall_h=best["total_wall_h"], estimated_cu=best["estimated_cu"],
                   target_steps_fit_budget=best["fits_budget"], target_steps_fit_half_budget=best["fits_half_budget"])
    else:
        fastest = min((o for o in options if o["ok"]), key=lambda o: o["total_wall_s"], default=None)
        out.update(recommended_concurrency=fastest["concurrency"] if fastest else None,
                   recommended_num_workers=fastest["num_workers"] if fastest else None,
                   target_steps_fit_budget=False, target_steps_fit_half_budget=False)
        if fastest:
            measure = {p: by.get((p, fastest["concurrency"], fastest["num_workers"])) for p in steps}
            out["largest_fitting_steps_multiple_of_10000"] = largest_fitting_steps(
                measure, steps, budget_cu / cu_per_hour, overhead)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="benchmark JSON path")
    p.add_argument("--repo", default=str(REPO_ROOT))
    p.add_argument("--policies", default="act,diffusion")
    p.add_argument("--concurrency", default="1,2,4,6")
    p.add_argument("--num_workers", default=None, help="default 0 with --fast_data, else 0,2,4")
    p.add_argument("--steps", type=int, default=300, help="steps per benchmark run (default 300)")
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu", "auto"))
    p.add_argument("--dataset_root_touch", default=None, help="override the touch dataset (code tests)")
    p.add_argument("--fast_data", action=argparse.BooleanOptionalAction, default=True,
                   help="pass --fast_data (default on; then only --num_workers 0 is measured)")
    p.add_argument("--threads", type=int, default=None, help="torch threads per run (default cpus // K, as run_queue)")
    p.add_argument("--target_steps_act", type=int, default=100_000)
    p.add_argument("--target_steps_dp", type=int, default=100_000)
    p.add_argument("--budget_cu", type=float, default=281.0)
    p.add_argument("--cu_per_hour", type=float, default=2.81, help="compute units per hour of the GPU type")
    p.add_argument("--overhead", type=float, default=1.10,
                   help="safety factor on the estimate (checkpoint copies, validation, restarts)")
    p.add_argument("--keep_runs", action="store_true")
    args = p.parse_args(argv)
    if args.num_workers is None:
        args.num_workers = "0" if args.fast_data else "0,2,4"
    if args.fast_data and _ints(args.num_workers) != [0]:
        p.error("--fast_data is used with --num_workers 0 only (policies.train interface)")
    repo = Path(args.repo).resolve()
    out = Path(args.out).resolve()
    log_dir = out.parent / (out.stem + "_logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    policies = [x for x in args.policies.split(",") if x]
    results = []
    for policy, k, w in itertools.product(policies, _ints(args.concurrency), _ints(args.num_workers)):
        print(f"{utc_now()} bench {policy} K={k} W={w} ...", flush=True)
        r = run_config(repo, policy, k, w, args, log_dir)
        print(f"{utc_now()}   ok={r['ok']} per-run steps/s={r['mean_steps_per_s_per_run']} "
              f"aggregate={r['aggregate_steps_per_s']} peak_mem_mib={r['peak_memory_used_mib']}", flush=True)
        results.append(r)
        atomic_write_json(out, {"partial": True, "measurements": results})
    steps = {"act": args.target_steps_act, "diffusion": args.target_steps_dp}
    steps = {p_: s for p_, s in steps.items() if p_ in policies}
    report = {
        "created_utc": utc_now(), "partial": False, "device": args.device, "gpu": gpu_info(),
        "cpu_count": os.cpu_count(), "bench_steps": args.steps, "versions": package_versions(KEY_PACKAGES),
        "fast_data": args.fast_data, "measurements": results, "plan": recommend(results, steps, args.budget_cu, args.cu_per_hour, args.overhead),
        "note": "speed only; scratch runs (names start with _) write nothing to results/",
    }
    atomic_write_json(out, report)
    plan = report["plan"]
    print(json.dumps({k: plan.get(k) for k in ("recommended_concurrency", "recommended_num_workers",
                                               "estimated_total_wall_h", "estimated_cu", "target_steps_fit_budget",
                                               "target_steps_fit_half_budget")}, indent=2))
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
