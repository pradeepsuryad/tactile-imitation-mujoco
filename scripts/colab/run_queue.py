"""Run the training grid on the Colab GPU, detached, with a status file you can poll.

Usage (from a Colab cell, inside the extracted bundle)::

    python scripts/colab/run_queue.py --out /content/drive/MyDrive/tactile-il/out \
        --concurrency K --num_workers W --detach

``--detach`` starts the queue in a new session (immune to the cell finishing) and returns at
once; the queue's own output goes to ``<out>/queue_stdout.log``. Poll ``<out>/queue_status.json``
(rewritten every ``--status_every`` seconds, default 10, never more than 30).

Behaviour:
- Default list: the 12 runs of docs/PROTOCOL.md §6, in a fixed order with each touch / notouch pair
  of the same policy and seed adjacent, so a pair runs side by side or back to back on the
  same GPU. The order never depends on any result; no run is selected or dropped by a result.
- Training writes to the fast local disk (``<repo>/runs``); the queue mirrors each run to
  ``<out>/runs/<run>`` every ``--sync_every`` seconds. Google Drive's file system has no
  symlinks, so LeRobot's ``checkpoints/last`` link is stored as ``checkpoints/last.txt``.
  A checkpoint folder is mirrored only once it is complete (``last`` points at it).
- A run whose ``<out>/runs/<run>/SHA256SUMS`` exists is finished and skipped. A run with a
  mirrored checkpoint is restored to local disk and continued with ``--resume`` (exact resume:
  optimizer, scheduler, step and RNG states; docs/PROTOCOL.md §10.22). A run with no checkpoint
  starts from step 0.
- ``--save_every`` is steps / 10 (checkpoints every 10% of the run, for resuming only).
- When a run finishes, the queue writes ``SHA256SUMS`` over the run folder and its
  ``results/train/<run>.json`` (paths relative to ``--out``), checks the mirrored copies against
  it, and only then writes ``SHA256SUMS`` to ``--out``, which marks the run finished.
- A failed run is retried (with ``--resume`` when a checkpoint exists) up to ``--max_attempts``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    KEY_PACKAGES,
    REPO_ROOT,
    SHA256SUMS_NAME,
    atomic_write_json,
    default_grid,
    iter_tree_files,
    package_versions,
    parse_run_name,
    read_sha256sums,
    sha256_file,
    train_cli_flags,
    utc_now,
    write_sha256sums,
)

LAST_MARKER = "last.txt"
DEFAULT_STEPS = 100_000
MAX_STATUS_EVERY_S = 30.0


# --------------------------------------------------------------------------------------
# Small helpers (unit-tested)
# --------------------------------------------------------------------------------------


def save_every_for(steps: int) -> int:
    """Checkpoint every 10% of the run (docs/PROTOCOL.md §10.22)."""
    return max(1, steps // 10)


def order_runs(names: list[str]) -> list[str]:
    """Fixed order for a given list: (seed, policy) pairs together, touch first.

    Only the run names decide the order; nothing measured does.
    """
    def key(name: str) -> tuple:
        policy, obs, seed = parse_run_name(name)
        return seed, ("act", "diffusion").index(policy), ("touch", "notouch").index(obs)
    return sorted(dict.fromkeys(names), key=key)


def gpu_info() -> dict[str, Any]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return {"gpu_name": None}
    if out.returncode != 0 or not out.stdout.strip():
        return {"gpu_name": None}
    first = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
    try:
        return {"gpu_name": first[0], "memory_used_mib": float(first[1]), "memory_total_mib": float(first[2]),
                "utilization_pct": float(first[3])}
    except (IndexError, ValueError):
        return {"gpu_name": first[0] if first else None}


def checkpoint_steps(ckpt_dir: Path) -> list[str]:
    if not ckpt_dir.is_dir():
        return []
    return sorted(p.name for p in ckpt_dir.iterdir() if p.is_dir() and not p.is_symlink() and p.name.isdigit())


def local_last_target(run_dir: Path) -> str | None:
    """The numbered checkpoint ``checkpoints/last`` points at (a complete checkpoint)."""
    last = run_dir / "checkpoints" / "last"
    if last.is_symlink():
        return Path(os.readlink(last)).name
    if last.is_dir():  # a copy instead of a link
        return None
    return None


def _copy_if_changed(src: Path, dst: Path) -> bool:
    if dst.is_file():
        s, d = src.stat(), dst.stat()
        if s.st_size == d.st_size and int(s.st_mtime) == int(d.st_mtime):
            return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.part")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    return True


def mirror_run(local_run: Path, durable_run: Path) -> int:
    """Copy a run folder to durable storage. Checkpoint folders are copied only up to the one
    ``last`` points at (complete ones); ``last`` itself becomes ``checkpoints/last.txt``, written
    after the folder it names. Returns the number of files copied."""
    if not local_run.is_dir():
        return 0
    last = local_last_target(local_run)
    copied = 0
    ckpt_root = local_run / "checkpoints"
    for path in iter_tree_files(local_run):
        rel = path.relative_to(local_run)
        if rel.parts[0] == "checkpoints":
            if len(rel.parts) < 2 or not rel.parts[1].isdigit():
                continue
            if last is None or rel.parts[1] > last:  # zero-padded names sort numerically
                continue
        copied += _copy_if_changed(path, durable_run / rel)
    if last is not None and (ckpt_root / last).is_dir():
        marker = durable_run / "checkpoints" / LAST_MARKER
        if not marker.is_file() or marker.read_text().strip() != last:
            marker.parent.mkdir(parents=True, exist_ok=True)
            tmp = marker.with_name(f".{LAST_MARKER}.part")
            tmp.write_text(last + "\n")
            os.replace(tmp, marker)
            copied += 1
    return copied


def restore_run(durable_run: Path, local_run: Path) -> str | None:
    """Copy a mirrored run back to local disk and recreate ``checkpoints/last``. Returns the
    checkpoint step restored, or ``None`` if there is no complete checkpoint."""
    marker = durable_run / "checkpoints" / LAST_MARKER
    if not marker.is_file():
        return None
    last = marker.read_text().strip()
    if not (durable_run / "checkpoints" / last / "pretrained_model" / "train_config.json").is_file():
        return None
    if local_run.exists():
        shutil.rmtree(local_run)
    for path in iter_tree_files(durable_run):
        rel = path.relative_to(durable_run)
        if rel.parts[0] == "checkpoints" and (len(rel.parts) < 2 or rel.parts[1] != last):
            continue  # only the checkpoint being resumed from is needed
        if rel.parts[0] == SHA256SUMS_NAME:
            continue
        dst = local_run / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)
    (local_run / "checkpoints" / "last").symlink_to(last)
    return last


def durable_state(out: Path, name: str, steps: int) -> tuple[str, str]:
    """``(state, detail)`` of a run from what is on durable storage."""
    run = out / "runs" / name
    sums = run / SHA256SUMS_NAME
    metrics = run / "train_metrics.json"
    if sums.is_file() and metrics.is_file():
        done = json.loads(metrics.read_text()).get("steps")
        if done != steps:
            return "conflict", f"finished with {done} steps, queue asks for {steps}"
        return "finished", "SHA256SUMS present"
    if (run / "checkpoints" / LAST_MARKER).is_file():
        return "resumable", (run / "checkpoints" / LAST_MARKER).read_text().strip()
    return "pending", ""


# --------------------------------------------------------------------------------------
# Queue
# --------------------------------------------------------------------------------------


@dataclass
class RunState:
    name: str
    policy: str
    obs: str
    seed: int
    steps: int
    state: str = "pending"  # pending, running, finished, failed, conflict
    detail: str = ""
    attempts: int = 0
    resumed_from: list[str] = field(default_factory=list)
    step: int | None = None
    last_loss: float | None = None
    steps_per_s: float | None = None
    eta_s: float | None = None
    pid: int | None = None
    exit_code: int | None = None
    started_utc: str | None = None
    finished_utc: str | None = None
    gpu_name: str | None = None
    log: str | None = None


class Queue:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.repo = Path(args.repo).resolve()
        self.out = Path(args.out).resolve()
        self.local_runs = self.repo / "runs"
        self.local_logs = self.repo / "colab_logs"
        self.progress_dir = self.repo / "colab_progress"
        self.procs: dict[str, subprocess.Popen] = {}
        self.log_handles: dict[str, Any] = {}
        self.gpu = gpu_info()
        self.started = time.time()
        self.stop = False
        names = order_runs(args.runs.split(",")) if args.runs else default_grid()
        self.runs: dict[str, RunState] = {}
        for name in names:
            policy, obs, seed = parse_run_name(name)
            steps = args.steps or (args.steps_act if policy == "act" else args.steps_dp)
            self.runs[name] = RunState(name, policy, obs, seed, steps, log=f"logs/{name}.log")

    # ---- logging ------------------------------------------------------------------
    def log(self, msg: str) -> None:
        line = f"{utc_now()} {msg}"
        print(line, flush=True)
        with open(self.out / "queue.log", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    # ---- status -------------------------------------------------------------------
    def write_status(self, final: bool = False) -> None:
        gpu = gpu_info()
        remaining = 0.0
        for r in self.runs.values():
            if r.state == "running" and r.eta_s:
                remaining += r.eta_s
        status = {
            "updated_utc": utc_now(),
            "final": final,
            "queue_pid": os.getpid(),
            "host": socket.gethostname(),
            "uptime_s": round(time.time() - self.started, 1),
            "gpu": gpu,
            "concurrency": self.args.concurrency,
            "num_workers": self.args.num_workers,
            "device": self.args.device,
            "counts": {s: sum(r.state == s for r in self.runs.values())
                       for s in ("pending", "running", "finished", "failed", "conflict")},
            "runs": {n: asdict(r) for n, r in self.runs.items()},
        }
        atomic_write_json(self.out / "queue_status.json", status)

    def poll_progress(self) -> None:
        for name, r in self.runs.items():
            if r.state != "running":
                continue
            p = self.progress_dir / f"{name}.json"
            if not p.is_file():
                continue
            try:
                prog = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            r.step = prog.get("step")
            r.last_loss = prog.get("loss")
            r.steps_per_s = prog.get("steps_per_s")
            if r.steps_per_s and r.step is not None:
                r.eta_s = round(max(0, r.steps - r.step) / r.steps_per_s, 1)

    # ---- one run ------------------------------------------------------------------
    def train_command(self, r: RunState, resume: bool) -> list[str]:
        a = self.args
        cmd = [sys.executable, str(self.repo / "scripts" / "colab" / "train_shim.py"),
               "--progress_file", str(self.progress_dir / f"{r.name}.json"), "--",
               "--policy", r.policy, "--obs", r.obs, "--seed", str(r.seed), "--steps", str(r.steps),
               "--threads", str(a.threads), "--device", a.device, "--save_every", str(save_every_for(r.steps)),
               "--num_workers", str(a.num_workers), "--run_name", r.name]
        root = a.dataset_root_touch if r.obs == "touch" else a.dataset_root_notouch
        if root:
            cmd += ["--dataset_root", root]
        if a.fast_data:
            cmd += ["--fast_data"]
        if a.skip_val:
            cmd += ["--skip_val"]
        cmd += ["--resume"] if resume else ["--overwrite"]
        return cmd

    def start(self, r: RunState) -> None:
        local = self.local_runs / r.name
        durable = self.out / "runs" / r.name
        resume = False
        if (local / "checkpoints" / "last" / "pretrained_model" / "train_config.json").is_file():
            resume = True
            r.resumed_from.append(f"local:{local_last_target(local)}")
        else:
            restored = restore_run(durable, local) if durable.is_dir() else None
            if restored is not None:
                resume = True
                r.resumed_from.append(f"durable:{restored}")
            elif durable.is_dir():
                # Mirrored files without a complete checkpoint: keep them aside, start over.
                stale = durable.with_name(f"{r.name}.stale-{int(time.time())}")
                durable.rename(stale)
                self.log(f"{r.name}: no complete checkpoint on durable storage; moved to {stale.name}, starting at 0")
        self.local_logs.mkdir(parents=True, exist_ok=True)
        self.progress_dir.mkdir(parents=True, exist_ok=True)
        (self.progress_dir / f"{r.name}.json").unlink(missing_ok=True)
        log_path = self.local_logs / f"{r.name}.log"
        # Keep earlier sessions' log (restored from durable storage on a new runtime).
        durable_log = self.out / "logs" / f"{r.name}.log"
        if not log_path.is_file() and durable_log.is_file():
            shutil.copy2(durable_log, log_path)
        fh = open(log_path, "a", encoding="utf-8")
        cmd = self.train_command(r, resume)
        fh.write(f"\n===== {utc_now()} attempt {r.attempts + 1} {'resume' if resume else 'start'}: "
                 f"{' '.join(cmd)}\n")
        fh.flush()
        env = {**os.environ, "PYTHONPATH": str(self.repo), "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1",
               "TQDM_MININTERVAL": "30", "WANDB_MODE": "disabled"}
        proc = subprocess.Popen(cmd, cwd=self.repo, stdout=fh, stderr=subprocess.STDOUT, env=env,
                                start_new_session=True)
        self.procs[r.name] = proc
        self.log_handles[r.name] = fh
        r.state, r.pid, r.exit_code = "running", proc.pid, None
        r.attempts += 1
        r.started_utc = utc_now()
        r.gpu_name = self.gpu.get("gpu_name") or ("cpu" if self.args.device == "cpu" else None)
        self.log(f"{r.name}: started (attempt {r.attempts}, {'resume' if resume else 'fresh'}) pid {proc.pid}")

    def sync(self, name: str) -> None:
        mirror_run(self.local_runs / name, self.out / "runs" / name)
        src = self.local_logs / f"{name}.log"
        if src.is_file():
            _copy_if_changed(src, self.out / "logs" / f"{name}.log")

    def finish(self, r: RunState) -> None:
        """Hash the finished run, mirror it, check the mirror, then mark it finished."""
        local = self.local_runs / r.name
        metrics_path = local / "train_metrics.json"
        if not metrics_path.is_file():
            raise RuntimeError("train exited 0 without train_metrics.json")
        metrics = json.loads(metrics_path.read_text())
        if metrics.get("steps") != r.steps:
            raise RuntimeError(f"train_metrics.json has {metrics.get('steps')} steps, expected {r.steps}")
        last = local_last_target(local)
        if last is None or int(last) != r.steps:
            raise RuntimeError(f"checkpoints/last points at {last}, expected the final step {r.steps}")
        self.sync(r.name)
        result = self.repo / "results" / "train" / f"{r.name}.json"
        files = [p for p in iter_tree_files(local)]
        # SHA256SUMS paths are relative to --out: runs/<run>/... and results/train/<run>.json
        entries = {}
        for p in files:
            rel = p.relative_to(local)
            if rel.parts[0] == "checkpoints" and (len(rel.parts) < 2 or not rel.parts[1].isdigit()):
                continue
            entries[f"runs/{r.name}/{rel.as_posix()}"] = sha256_file(p)
        if not r.name.startswith("_"):
            if not result.is_file():
                raise RuntimeError(f"{result} missing")
            durable_result = self.out / "results" / "train" / f"{r.name}.json"
            _copy_if_changed(result, durable_result)
            entries[f"results/train/{r.name}.json"] = sha256_file(result)
        # Files only on durable storage (checkpoints of an earlier runtime, mirrored once complete).
        durable_run = self.out / "runs" / r.name
        for p in iter_tree_files(durable_run):
            rel = f"runs/{r.name}/{p.relative_to(durable_run).as_posix()}"
            if rel not in entries and not p.name.endswith(".part") and p.name != SHA256SUMS_NAME \
                    and p.name != LAST_MARKER:
                entries[rel] = sha256_file(p)
        entries[f"runs/{r.name}/checkpoints/{LAST_MARKER}"] = sha256_file(
            self.out / "runs" / r.name / "checkpoints" / LAST_MARKER)
        bad = [rel for rel, h in entries.items() if sha256_file(self.out / rel) != h]
        if bad:
            raise RuntimeError(f"mirrored copies differ from the local run: {bad[:5]}")
        lines = "\n".join(f"{h}  {rel}" for rel, h in sorted(entries.items())) + "\n"
        tmp = self.out / "runs" / r.name / f".{SHA256SUMS_NAME}.part"
        tmp.write_text(lines)
        os.replace(tmp, self.out / "runs" / r.name / SHA256SUMS_NAME)
        r.state, r.finished_utc = "finished", utc_now()
        r.step = r.steps
        r.gpu_name = metrics.get("gpu_name") or r.gpu_name
        r.detail = f"steps_per_s={metrics.get('steps_per_s')} n_resumes={metrics.get('n_resumes')}"
        r.eta_s = 0.0
        self.log(f"{r.name}: finished ({r.detail}); {len(entries)} files in SHA256SUMS")

    def reap(self) -> None:
        for name, proc in list(self.procs.items()):
            code = proc.poll()
            if code is None:
                continue
            self.log_handles.pop(name).close()
            del self.procs[name]
            r = self.runs[name]
            r.exit_code, r.pid = code, None
            if code == 0:
                try:
                    self.finish(r)
                    continue
                except Exception as exc:  # noqa: BLE001 - recorded and retried
                    r.detail = f"post-run check failed: {exc}"
            else:
                r.detail = f"exit code {code}"
            self.sync(name)
            if r.attempts < self.args.max_attempts and not self.stop:
                r.state = "pending"
                self.log(f"{name}: {r.detail}; will retry (attempt {r.attempts + 1}/{self.args.max_attempts})")
            else:
                r.state = "failed"
                self.log(f"{name}: FAILED ({r.detail}); see logs/{name}.log")

    # ---- main loop ----------------------------------------------------------------
    def classify(self) -> None:
        for name, r in self.runs.items():
            state, detail = durable_state(self.out, name, r.steps)
            if state in ("finished", "conflict"):
                r.state, r.detail = state, detail
                if state == "finished":
                    r.step = r.steps
                self.log(f"{name}: {state} ({detail})")
            elif state == "resumable":
                r.detail = f"checkpoint {detail} on durable storage"

    def run(self) -> int:
        self.classify()
        last_status = last_sync = 0.0
        status_every = min(self.args.status_every, MAX_STATUS_EVERY_S)
        while True:
            self.reap()
            running = [n for n, r in self.runs.items() if r.state == "running"]
            if not self.stop:
                for name, r in self.runs.items():
                    if len(running) >= self.args.concurrency:
                        break
                    if r.state == "pending":
                        self.start(r)
                        running.append(name)
            now = time.time()
            if now - last_sync >= self.args.sync_every:
                for name in running:
                    self.sync(name)
                last_sync = now
            if now - last_status >= status_every:
                self.poll_progress()
                self.write_status()
                last_status = now
            if not self.procs and (self.stop or not any(r.state == "pending" for r in self.runs.values())):
                break
            time.sleep(1.0)
        self.poll_progress()
        self.write_status(final=True)
        bad = [n for n, r in self.runs.items() if r.state in ("failed", "conflict")]
        self.log(f"queue done: {sum(r.state == 'finished' for r in self.runs.values())} finished, "
                 f"{len(bad)} failed/conflict {bad}")
        return 1 if bad or self.stop else 0

    def handle_signal(self, signum: int, _frame: Any) -> None:
        self.stop = True
        self.log(f"signal {signum}: stopping; running jobs are terminated and resume next time")
        for proc in self.procs.values():
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except OSError:
                pass


def acquire_lock(out: Path) -> str | None:
    """One queue per output folder. A lock from another host (an old runtime) or a dead pid is stale."""
    lock = out / "queue.lock"
    host = socket.gethostname()
    if lock.is_file():
        try:
            info = json.loads(lock.read_text())
        except ValueError:
            info = {}
        if info.get("host") == host and info.get("pid"):
            try:
                os.kill(int(info["pid"]), 0)
                return f"another queue (pid {info['pid']}) is running on this output folder"
            except OSError:
                pass
    atomic_write_json(lock, {"pid": os.getpid(), "host": host, "since_utc": utc_now()})
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="durable output folder (a Google Drive folder on Colab)")
    p.add_argument("--repo", default=str(REPO_ROOT), help="extracted bundle root (default: this repo)")
    p.add_argument("--runs", default=None, help="comma-separated run names (default: the 12 runs of §6)")
    p.add_argument("--concurrency", type=int, default=2, help="runs trained at the same time (K)")
    p.add_argument("--steps_act", type=int, default=DEFAULT_STEPS)
    p.add_argument("--steps_dp", type=int, default=DEFAULT_STEPS)
    p.add_argument("--steps", type=int, default=None, help="override both step counts (code tests)")
    p.add_argument("--num_workers", type=int, default=0, help="data-loader workers per run (W)")
    p.add_argument("--threads", type=int, default=None, help="torch threads per run (default cpus // K)")
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu", "auto"))
    p.add_argument("--fast_data", action=argparse.BooleanOptionalAction, default=True,
                   help="pass --fast_data to policies.train (default on, with --num_workers 0; docs/PROTOCOL.md §10.27 "
                        "allows it only for all 12 runs or none; --no-fast_data turns it off)")
    p.add_argument("--skip_val", action="store_true", help="pass --skip_val (code tests only)")
    p.add_argument("--dataset_root_touch", default=None, help="override the touch dataset (code tests)")
    p.add_argument("--dataset_root_notouch", default=None, help="override the notouch dataset (code tests)")
    p.add_argument("--max_attempts", type=int, default=3)
    p.add_argument("--status_every", type=float, default=10.0)
    p.add_argument("--sync_every", type=float, default=60.0)
    p.add_argument("--skip_verify", action="store_true", help="do not run verify_bundle before training")
    p.add_argument("--detach", action="store_true", help="start in the background and return at once")
    args = p.parse_args(argv)
    if args.fast_data and args.num_workers != 0:
        p.error("--fast_data is used with --num_workers 0 (policies.train interface)")
    if args.concurrency < 1 or args.num_workers < 0 or args.max_attempts < 1:
        p.error("--concurrency and --max_attempts must be >= 1, --num_workers >= 0")
    if args.threads is None:
        args.threads = max(1, (os.cpu_count() or 1) // args.concurrency)
    return args


def detach(argv: list[str], out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    child_argv = [a for a in argv if a != "--detach"]
    stdout = open(out / "queue_stdout.log", "a", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *child_argv], stdout=stdout,
                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                            cwd=str(Path(__file__).resolve().parents[2]))
    (out / "queue.pid").write_text(f"{proc.pid}\n")
    print(json.dumps({"detached_pid": proc.pid, "status": str(out / "queue_status.json"),
                      "log": str(out / "queue.log"), "stdout": str(out / "queue_stdout.log")}))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    out = Path(args.out).resolve()
    if args.detach:
        return detach(argv, out)
    out.mkdir(parents=True, exist_ok=True)
    problem = acquire_lock(out)
    if problem:
        print(f"[run_queue] {problem}", file=sys.stderr)
        return 2
    queue = Queue(args)
    signal.signal(signal.SIGTERM, queue.handle_signal)
    signal.signal(signal.SIGINT, queue.handle_signal)
    queue.log(f"queue start: pid {os.getpid()} repo {queue.repo} out {out} runs {list(queue.runs)} "
              f"K={args.concurrency} W={args.num_workers} threads={args.threads} device={args.device}")
    repo = queue.repo
    if args.fast_data and "--fast_data" not in train_cli_flags(repo):
        queue.log("refusing: --fast_data was asked for but policies.train has no --fast_data option")
        return 2
    if not args.skip_verify:
        code = subprocess.run([sys.executable, str(repo / "scripts" / "colab" / "verify_bundle.py"),
                               "--root", str(repo), "--report", str(out / "bundle_verify.json")]).returncode
        if code != 0:
            queue.log(f"refusing: verify_bundle failed (see {out / 'bundle_verify.json'})")
            return 3
        queue.log("bundle verified (all file and dataset folder hashes match)")
    atomic_write_json(out / "queue_config.json", {
        "started_utc": utc_now(), "argv": argv, "args": vars(args), "gpu": queue.gpu,
        "versions": package_versions(KEY_PACKAGES), "save_every": {n: save_every_for(r.steps)
                                                                   for n, r in queue.runs.items()},
        "order": list(queue.runs)})
    return queue.run()


if __name__ == "__main__":
    raise SystemExit(main())
