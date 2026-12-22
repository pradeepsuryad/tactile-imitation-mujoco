"""Paired evaluation of every trained run, plus the scripted expert reference.

    python -m eval.run_all [--sigmas 2 4] [--n_episodes 50] [--workers N]
                           [--runs GLOB] [--skip_expert] [--out_dir results]

Protocol (docs/PROTOCOL.md §8): every run in ``runs/`` named
``{policy}_{obs}_s{seed}`` is rolled out on the same evaluation seeds
(``10_000 + i``) at each noise level, so episodes are paired across runs and
conditions. Outputs:

* ``{out_dir}/eval/{run}_sigma{σ}.jsonl``  one line per episode
* ``{out_dir}/eval/timing.json``           wall time and episodes per minute of each invocation
* ``{out_dir}/summary.json``               aggregated from *all* jsonl files in ``{out_dir}/eval``

Resume-safe: a (run, sigma) file is written in one atomic step only when all of
its episodes finished, and a finished file is skipped on the next invocation.
If a worker fails, no file is written for that (run, sigma) and the next
invocation re-runs the whole file. Results are never appended to or patched.

Episodes run in a process pool (one torch thread per worker). The outcome of
an episode depends only on (run, sigma, eval seed), not on the worker or on
the order of execution.

``--dummy`` and ``--mock_env`` are for dry runs of the harness itself and
refuse to write into ``results/`` (docs/PROTOCOL.md §10.7).
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval.metrics import load_eval_dir, read_jsonl, summarize
from eval.protocol import (
    EXPERT_RUN,
    N_EVAL_EPISODES,
    OBS_MODES,
    POLICIES,
    RUN_NAME_RE,
    SIGMAS_MM,
    TRAIN_SEEDS,
    eval_seeds,
    parse_run_name,
    result_filename,
    sigma_value,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
_THREAD_ENV_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")

# Per-worker caches (one process each): the loaded policy and the environment.
_POLICY_CACHE: dict[str, Any] = {}
_ENV_CACHE: dict[tuple[float, bool], Any] = {}


# --------------------------------------------------------------------------
# Worker side
# --------------------------------------------------------------------------
def _init_worker() -> None:
    """Pin every numeric library in this worker to a single thread."""
    for var in _THREAD_ENV_VARS:
        os.environ[var] = "1"


def _get_policy(spec: dict[str, Any], eval_seed: int) -> Any:
    """Build (or fetch from the worker cache) the policy described by ``spec``."""
    impl = spec["impl"]
    if impl == "scripted_expert":
        from expert.scripted import ScriptedInsertionExpert

        return ScriptedInsertionExpert(int(eval_seed))  # action noise is off by default (docs/PROTOCOL.md §10.5)
    key = spec["run"]
    if key not in _POLICY_CACHE:
        _POLICY_CACHE.clear()  # keep at most one loaded policy per worker
        if impl == "dummy":
            from eval.dummy_policy import DummyPolicy

            _POLICY_CACHE[key] = DummyPolicy(obs_mode=spec["obs"], seed=spec["seed"])
        elif impl == "policy_runner":
            import torch

            torch.set_num_threads(1)
            from policies.infer import PolicyRunner

            _POLICY_CACHE[key] = PolicyRunner(spec["run_dir"], spec["obs"], device=spec.get("device", "cpu"))
        else:
            raise ValueError(f"unknown policy impl {impl!r}")
    return _POLICY_CACHE[key]


def _get_env(sigma_mm: float, eval_seed: int, mock: bool, fresh: bool) -> Any:
    """Environment for one episode: reused per worker and noise level, or freshly built."""
    if mock:
        from eval.mock_env import MockInsertionEnv

        def factory(seed: int, sigma: float) -> Any:
            return MockInsertionEnv(seed=seed, noise_sigma_mm=sigma)
    else:
        from eval.rollout import make_env as factory
    if fresh:
        return factory(int(eval_seed), float(sigma_mm))
    key = (float(sigma_mm), bool(mock))
    if key not in _ENV_CACHE:
        _ENV_CACHE[key] = factory(int(eval_seed), float(sigma_mm))
    return _ENV_CACHE[key]


def run_chunk(task: dict[str, Any]) -> dict[str, Any]:
    """Run a few episodes of one (run, sigma) file. Never raises: an error is
    returned so the parent can mark the whole file as failed."""
    t0 = time.perf_counter()
    try:
        from eval.rollout import run_episode

        spec, sigma = task["spec"], task["sigma_mm"]
        meta = {"run": spec["run"], "policy": spec["policy"], "obs": spec["obs"], "seed": spec["seed"]}
        records = []
        for seed in task["eval_seeds"]:
            policy = _get_policy(spec, seed)
            env = _get_env(sigma, seed, task["mock_env"], task["fresh_env"])
            rec = run_episode(policy, seed, sigma, env=env, meta=meta)
            rec["policy_impl"] = spec["impl"]
            rec["policy_fingerprint"] = spec["policy_fingerprint"]
            rec["env_fingerprint"] = task["env_fingerprint"]
            records.append(rec)
        return {"file": task["file"], "records": records, "wall_s": time.perf_counter() - t0}
    except Exception:  # noqa: BLE001 - reported to the parent, which fails the file
        return {"file": task["file"], "error": traceback.format_exc(), "wall_s": time.perf_counter() - t0}


# --------------------------------------------------------------------------
# Parent side
# --------------------------------------------------------------------------
def default_workers() -> int:
    """Usable CPUs minus one (leaves a core for the parent process and the OS)."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 2
    return max(1, n - 1)


def discover_runs(runs_dir: Path, pattern: str) -> list[str]:
    """Run directories named ``{policy}_{obs}_s{seed}`` that match the glob, sorted."""
    if not runs_dir.is_dir():
        return []
    names = [p.name for p in runs_dir.iterdir() if p.is_dir() and RUN_NAME_RE.match(p.name)]
    return sorted(n for n in names if fnmatch.fnmatch(n, pattern))


def grid_run_names(pattern: str) -> list[str]:
    """The 12 run names of the training grid (docs/PROTOCOL.md §6) that match the glob."""
    names = [f"{p}_{o}_s{s}" for p in POLICIES for o in OBS_MODES for s in TRAIN_SEEDS]
    return [n for n in names if fnmatch.fnmatch(n, pattern)]


def _sha256_files(paths: list[Path]) -> str:
    """Short SHA-256 over the bytes of the given files, in the given order."""
    h = hashlib.sha256()
    for path in paths:
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()[:16]


def checkpoint_file(run_dir: Path) -> Path | None:
    """The weights file ``PolicyRunner`` loads for a run (same search order as ``policies.infer``)."""
    for cand in (run_dir / "checkpoints" / "last" / "pretrained_model", run_dir / "pretrained_model", run_dir):
        if (cand / "config.json").is_file() and (cand / "model.safetensors").is_file():
            return cand / "model.safetensors"
    return None


def policy_fingerprint(spec: dict[str, Any]) -> str | None:
    """What produced the actions: the trained weights, or the source of a scripted policy.

    Stored in every record and compared on resume, so a (run, sigma) file is
    only treated as finished for the checkpoint that is on disk now.
    """
    if spec["impl"] == "policy_runner":
        # EVAL-1: weights + config + pre/post-processor statistics (normalisation), each with its file name
        weights = checkpoint_file(Path(spec["run_dir"]))
        if weights is None:
            return None
        d = weights.parent
        files = [d / "config.json", weights] + [
            p for p in d.iterdir() if p.is_file() and p.name.startswith(("policy_preprocessor", "policy_postprocessor"))]
        h = hashlib.sha256()
        for path in sorted(files, key=lambda p: p.name):
            h.update(path.name.encode("utf-8") + b"\0")
            h.update(path.read_bytes())
        return h.hexdigest()[:16]
    source = {"scripted_expert": REPO_ROOT / "expert" / "scripted.py",
              "dummy": REPO_ROOT / "eval" / "dummy_policy.py"}[spec["impl"]]
    return _sha256_files([source])


def env_fingerprint(mock: bool) -> str:
    """Short hash of the simulator and controller sources the episodes run on."""
    if mock:
        return _sha256_files([REPO_ROOT / "eval" / "mock_env.py"])
    return _sha256_files(sorted((REPO_ROOT / "sim").glob("*.py")) + sorted((REPO_ROOT / "control").glob("*.py")))


def file_state(path: Path, spec: dict[str, Any], sigma_mm: float, seeds: list[int], env_fp: str) -> str:
    """``"missing"``, ``"finished"`` or ``"mismatch"``.

    Finished means: exactly the requested episodes, produced by the same policy
    implementation and fingerprint (checkpoint) and on the same simulator
    sources as this invocation would use.
    """
    if not path.exists():
        return "missing"
    try:
        recs = read_jsonl(path)
    except (json.JSONDecodeError, OSError):
        return "mismatch"
    ok = (
        len(recs) == len(seeds)
        and sorted(int(r["eval_seed"]) for r in recs) == sorted(seeds)
        and all(
            r.get("run") == spec["run"]
            and float(r.get("sigma_mm", -1)) == float(sigma_mm)
            and r.get("policy_impl") == spec["impl"]
            and r.get("policy_fingerprint") == spec["policy_fingerprint"]
            and r.get("env_fingerprint") == env_fp
            and "sustained_peak_wrist_force_n" in r  # docs/PROTOCOL.md §10.24: older files are re-run
            for r in recs
        )
    )
    return "finished" if ok else "mismatch"


def eval_environment(device: str) -> dict[str, Any]:
    """Machine and library versions of this evaluation, for the report's Compute section.
    Read from the running interpreter; a library that cannot be imported is recorded as None."""
    import platform
    from importlib import metadata

    def version(dist: str) -> str | None:
        try:
            return metadata.version(dist)
        except metadata.PackageNotFoundError:
            return None

    return {
        "device": device,
        "platform": platform.platform(),
        "wsl": "microsoft" in platform.release().lower(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "torch_version": version("torch"),
        "lerobot_version": version("lerobot"),
        "mujoco_version": version("mujoco"),
        "numpy_version": version("numpy"),
    }


def write_jsonl_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    """Write all records of one file, then rename into place (never a partial file)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for rec in sorted(records, key=lambda r: int(r["eval_seed"])):
            f.write(json.dumps(rec, allow_nan=False) + "\n")
    os.replace(tmp, path)


def write_json_atomic(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def is_inside_results(out_dir: Path) -> bool:
    """True when ``out_dir`` is the repository's ``results/`` folder or below it."""
    results = (REPO_ROOT / "results").resolve()
    out = out_dir.resolve()
    return out == results or results in out.parents


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sigmas", type=float, nargs="+", default=list(SIGMAS_MM), help="noise levels in mm")
    p.add_argument("--n_episodes", type=int, default=N_EVAL_EPISODES, help="eval seeds 10000 .. 10000+n-1")
    p.add_argument("--n_episodes_sigma", type=str, nargs="*", default=[], metavar="SIGMA=N",
                   help="per-sigma override of --n_episodes (first N eval seeds), e.g. 4=25 (docs/PROTOCOL.md §10.18 cut 1)")
    p.add_argument("--workers", type=int, default=default_workers())
    p.add_argument("--runs", type=str, default="*", help="glob over run names, e.g. 'act_*' or '*_s0'")
    p.add_argument("--skip_expert", action="store_true", help="do not evaluate the scripted expert reference")
    p.add_argument("--runs_dir", type=str, default="runs")
    p.add_argument("--out_dir", type=str, default="results", help="writes {out_dir}/eval/ and {out_dir}/summary.json")
    p.add_argument("--chunk", type=int, default=10, help="episodes per worker task")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--fresh_env", action="store_true", help="build a new environment for every episode")
    p.add_argument("--replace_mismatched", action="store_true",
                   help="re-run whole files whose episode list differs from the requested one")
    p.add_argument("--dummy", action="store_true",
                   help="dry run: the 12 grid run names backed by eval.dummy_policy (never into results/)")
    p.add_argument("--mock_env", action="store_true",
                   help="dry run: kinematic stand-in environment (never into results/)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    if (args.dummy or args.mock_env) and is_inside_results(out_dir):
        print("error: --dummy/--mock_env outputs are not results; choose an --out_dir outside results/ "
              "(for example runs/_scratch/<name>)", file=sys.stderr)
        return 2
    eval_dir = out_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    for var in _THREAD_ENV_VARS:  # inherited by the workers
        os.environ[var] = "1"

    sigmas = [float(s) for s in args.sigmas]
    n_by_sigma = {s: int(args.n_episodes) for s in sigmas}
    for item in args.n_episodes_sigma:
        k, _, v = item.partition("=")
        n_by_sigma[float(k)] = int(v)
    seeds_by_sigma = {s: eval_seeds(n_by_sigma[s]) for s in sigmas}
    seeds = seeds_by_sigma[sigmas[0]]  # for the log line; files use seeds_by_sigma
    runs_dir = Path(args.runs_dir)

    specs: list[dict[str, Any]] = []
    run_names = grid_run_names(args.runs) if args.dummy else discover_runs(runs_dir, args.runs)
    for name in run_names:
        policy, obs, seed = parse_run_name(name)
        specs.append({"impl": "dummy" if args.dummy else "policy_runner", "run": name, "policy": policy,
                      "obs": obs, "seed": seed, "run_dir": str(runs_dir / name), "device": args.device})
    if not args.skip_expert:
        policy, obs, seed = parse_run_name(EXPERT_RUN)
        specs.append({"impl": "scripted_expert", "run": EXPERT_RUN, "policy": policy, "obs": obs, "seed": seed})

    # Tie every record to what produced it: the weights (or scripted source) and the simulator sources.
    env_fp = env_fingerprint(args.mock_env)
    failed: dict[str, str] = {}
    not_trained = []
    for spec in specs:
        spec["policy_fingerprint"] = policy_fingerprint(spec)
        if spec["impl"] == "policy_runner" and is_inside_results(out_dir) \
                and not (REPO_ROOT / "results" / "train" / f"{spec['run']}.json").is_file():
            not_trained.append(spec["run"])
    if not_trained:
        print(f"error: no results/train/<run>.json for {not_trained}: training has not finished for these runs. "
              "Evaluate them once it has, or exclude them with --runs.", file=sys.stderr)
        return 2

    # Plan: one output file per (run, sigma); skip the finished ones.
    todo: dict[str, dict[str, Any]] = {}
    skipped, mismatched = [], []
    for spec in specs:
        for sigma in sigmas:
            fname = result_filename(spec["run"], sigma)
            if spec["policy_fingerprint"] is None:
                failed[fname] = f"no trained policy (config.json + model.safetensors) under {spec['run_dir']}"
                print(f"[eval] FAILED {fname}: {failed[fname]}", file=sys.stderr, flush=True)
                continue
            state = file_state(eval_dir / fname, spec, sigma, seeds_by_sigma[sigma], env_fp)
            if state == "finished":
                skipped.append(fname)
            elif state == "mismatch" and not args.replace_mismatched:
                mismatched.append(fname)
            else:
                todo[fname] = {"spec": spec, "sigma_mm": sigma}
    if mismatched:
        print("error: these files exist but do not match this invocation (different episode list than "
              f"n_episodes={args.n_episodes}, or a different policy implementation, checkpoint or simulator "
              f"source): {mismatched}\n"
              "Use another --out_dir, or --replace_mismatched to re-run them whole.",
              file=sys.stderr)
        return 2

    chunk = max(1, int(args.chunk))
    tasks = []
    # Slowest policies first (diffusion sampling costs the most per step), so the
    # pool stays evenly loaded to the end. The order has no effect on any record.
    cost_rank = {"diffusion": 0, "act": 1, "expert": 2}
    for fname, job in sorted(todo.items(), key=lambda kv: cost_rank.get(kv[1]["spec"]["policy"], 3)):
        fseeds = seeds_by_sigma[job["sigma_mm"]]
        for i in range(0, len(fseeds), chunk):
            tasks.append({"file": fname, "spec": job["spec"], "sigma_mm": job["sigma_mm"],
                          "eval_seeds": fseeds[i:i + chunk], "mock_env": args.mock_env,
                          "fresh_env": args.fresh_env, "env_fingerprint": env_fp})
    n_workers = max(1, min(int(args.workers), max(1, len(tasks))))
    print(f"[eval] runs={len(run_names)} expert={'no' if args.skip_expert else 'yes'} "
          f"sigmas={[sigma_value(s) for s in sigmas]} n_episodes={ {sigma_value(s): len(v) for s, v in seeds_by_sigma.items()} } "
          f"files: todo={len(todo)} finished={len(skipped)} workers={n_workers} chunk={chunk}", flush=True)

    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    t0 = time.perf_counter()
    pending: dict[str, list[dict[str, Any]]] = {f: [] for f in todo}
    remaining = {f: sum(1 for t in tasks if t["file"] == f) for f in todo}
    worker_s = {f: 0.0 for f in todo}
    written: list[str] = []

    if tasks:
        import multiprocessing as mp

        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn"),
                                 initializer=_init_worker) as pool:
            futures = {pool.submit(run_chunk, t): t["file"] for t in tasks}
            for fut in as_completed(futures):
                fname = futures[fut]
                try:
                    res = fut.result()
                except Exception as exc:  # a worker process died (BrokenProcessPool) or similar
                    res = {"file": fname, "error": f"{type(exc).__name__}: {exc}", "wall_s": 0.0}
                worker_s[fname] += float(res.get("wall_s", 0.0))
                if "error" in res:
                    if fname not in failed:
                        failed[fname] = res["error"]
                        print(f"[eval] FAILED {fname}\n{res['error']}", file=sys.stderr, flush=True)
                    continue
                pending[fname].extend(res["records"])
                remaining[fname] -= 1
                if remaining[fname] == 0 and fname not in failed:
                    write_jsonl_atomic(eval_dir / fname, pending[fname])
                    written.append(fname)
                    n_ok = sum(1 for r in pending[fname] if r["success"])
                    print(f"[eval] {fname}: {n_ok}/{len(pending[fname])} success "
                          f"({time.perf_counter() - t0:.1f} s elapsed)", flush=True)
    wall_s = time.perf_counter() - t0

    n_done = sum(len(pending[f]) for f in written)
    timing_path = eval_dir / "timing.json"
    timing = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else []
    timing.append({
        "started_at": started_at,
        "wall_s": wall_s,
        "episodes": n_done,
        "episodes_per_min": (60.0 * n_done / wall_s) if (n_done and wall_s > 0) else None,
        "workers": n_workers,
        "chunk": chunk,
        "cpu_count": os.cpu_count(),
        "files_written": sorted(written),
        "files_skipped_finished": sorted(skipped),
        "files_failed": sorted(failed),
        "worker_seconds_per_file": {f: worker_s[f] for f in sorted(written)},
        "dummy_policy": bool(args.dummy),
        "mock_env": bool(args.mock_env),
        "fresh_env": bool(args.fresh_env),
        "env_fingerprint": env_fp,
    })
    write_json_atomic(timing_path, timing)

    records = load_eval_dir(eval_dir)
    if not records:
        print("error: nothing was evaluated and no earlier results exist "
              f"(no runs matching {args.runs!r} in {runs_dir}/?)", file=sys.stderr)
        return 1
    summary = summarize(records)
    summary["runs_dir"] = str(runs_dir)  # recompute_check reads it to verify the checkpoint fingerprints
    summary["eval_environment"] = eval_environment(args.device)  # where evaluation ran (README "Compute" section)
    write_json_atomic(out_dir / "summary.json", summary)
    rate = f"{60.0 * n_done / wall_s:.1f}" if (n_done and wall_s > 0) else "n/a"
    print(f"[eval] wrote {len(written)} files, {n_done} episodes in {wall_s:.1f} s "
          f"({rate} episodes/min, {n_workers} workers); summary: {out_dir / 'summary.json'} "
          f"({len(summary['conditions'])} conditions, {len(summary['comparisons'])} comparisons, "
          f"{len(summary['expert'])} expert entries)", flush=True)
    if summary["missing_from_protocol"]:
        print(f"[eval] note: {len(summary['missing_from_protocol'])} (run, sigma) files of the full "
              "protocol are absent; see summary['missing_from_protocol']", flush=True)
    if failed:
        print(f"[eval] {len(failed)} file(s) failed and were not written: {sorted(failed)}. "
              "Run the same command again to re-run them whole.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
