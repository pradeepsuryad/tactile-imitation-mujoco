"""`scripts/train_all.sh` is re-runnable: a run whose `results/train/<run>.json` exists is skipped,
every other run is started with `--overwrite`.

The script runs in a temporary directory with a stub `python` first on PATH, so no training
starts and nothing is written into the repository's `results/` or `logs/`.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.helpers import REPO_ROOT

SCRIPT = REPO_ROOT / "scripts" / "train_all.sh"
RUNS = [f"{p}_{o}_s{s}" for p in ("act", "diffusion") for o in ("touch", "notouch") for s in (0, 1, 2)]
DONE = ["act_touch_s0", "diffusion_notouch_s2", "act_notouch_s1"]
STUB = """#!/usr/bin/env bash
printf '%s\\n' "$@" > "$STUB_CALLS/call_$$"
exit 0
"""


def _listing(path: Path) -> list[str]:
    return sorted(str(p.relative_to(path)) for p in path.rglob("*")) if path.exists() else []


def _parse(args: list[str]) -> dict[str, str | bool]:
    out: dict[str, str | bool] = {}
    i = 0
    while i < len(args):
        a = args[i]
        if a.startswith("--") and i + 1 < len(args) and not args[i + 1].startswith("--"):
            out[a[2:]] = args[i + 1]
            i += 2
        elif a.startswith("--"):
            out[a[2:]] = True
            i += 1
        else:
            out.setdefault("_positional", "")
            out["_positional"] = f"{out['_positional']} {a}".strip()
            i += 1
    return out


def test_train_all_skips_finished_runs_and_overwrites_the_rest(tmp_path):
    if not SCRIPT.exists():
        pytest.skip("scripts/train_all.sh is not present")
    if shutil.which("bash") is None:
        pytest.skip("bash is not available")
    real_results = _listing(REPO_ROOT / "results")
    work = tmp_path / "work"
    (work / "results" / "train").mkdir(parents=True)
    for run in DONE:
        (work / "results" / "train" / f"{run}.json").write_text("{}")
    stub_dir, calls = tmp_path / "bin", tmp_path / "calls"
    stub_dir.mkdir()
    calls.mkdir()
    stub = stub_dir / "python"
    stub.write_text(STUB)
    stub.chmod(0o755)
    env = dict(os.environ, PATH=f"{stub_dir}{os.pathsep}{os.environ.get('PATH', '')}", STUB_CALLS=str(calls))

    proc = subprocess.run(["bash", str(SCRIPT), "11", "7", "1"], cwd=work, env=env,
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, f"train_all.sh returned {proc.returncode}:\n{proc.stdout}\n{proc.stderr}"

    started: dict[str, dict] = {}
    for f in sorted(calls.iterdir()):
        args = [a for a in f.read_text().splitlines() if a]
        assert args[:2] == ["-m", "policies.train"], f"unexpected python call {args}"
        parsed = _parse(args[2:])
        run = f"{parsed['policy']}_{parsed['obs']}_s{parsed['seed']}"
        assert run not in started, f"{run} started twice"
        started[run] = parsed

    assert sorted(started) == sorted(set(RUNS) - set(DONE)), f"started {sorted(started)}"
    for run, parsed in started.items():
        assert parsed.get("overwrite") is True, f"{run} started without --overwrite: {parsed}"
        assert parsed["steps"] == ("11" if run.startswith("act_") else "7"), f"{run}: {parsed}"
        assert parsed["threads"] == "1", f"{run}: {parsed}"
    for run in DONE:
        assert f"skipped {run}" in proc.stdout, f"no skip message for {run}:\n{proc.stdout}"
        assert (work / "results" / "train" / f"{run}.json").read_text() == "{}", f"{run} result was touched"
    assert _listing(REPO_ROOT / "results") == real_results, "the test changed the repository's results/"


def test_train_all_with_every_run_finished_starts_nothing(tmp_path):
    if not SCRIPT.exists():
        pytest.skip("scripts/train_all.sh is not present")
    if shutil.which("bash") is None:
        pytest.skip("bash is not available")
    work = tmp_path / "work"
    (work / "results" / "train").mkdir(parents=True)
    for run in RUNS:
        (work / "results" / "train" / f"{run}.json").write_text("{}")
    stub_dir, calls = tmp_path / "bin", tmp_path / "calls"
    stub_dir.mkdir()
    calls.mkdir()
    (stub_dir / "python").write_text(STUB)
    (stub_dir / "python").chmod(0o755)
    env = dict(os.environ, PATH=f"{stub_dir}{os.pathsep}{os.environ.get('PATH', '')}", STUB_CALLS=str(calls))
    proc = subprocess.run(["bash", str(SCRIPT), "11", "7", "1"], cwd=work, env=env,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert list(calls.iterdir()) == [], "a finished run was started again"
    assert proc.stdout.count("skipped ") == len(RUNS)
