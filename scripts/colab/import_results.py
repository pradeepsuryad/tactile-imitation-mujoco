"""Import Colab training outputs (``colab_out.tar.gz``) into this repository, after checks.

Usage, from the repository root::

    python scripts/colab/import_results.py --tar colab_returns/colab_out.tar.gz \
        [--sha256 colab_returns/colab_out.sha256] [--dest .] [--allow_mismatch] [--overwrite]

Checks (any failure refuses the import, unless ``--allow_mismatch``, which imports anyway and
records every violation in ``colab_import.json`` for the README):
1. the tarball's sha256 against ``colab_out.sha256``;
2. every packed file against ``PACK_MANIFEST.json`` (no unlisted files, no links, no paths
   outside the archive);
3. every run's files against the ``SHA256SUMS`` written on Colab; the metrics, the final
   checkpoint and ``results/train/<run>.json`` (identical to ``train_metrics.json``) present;
4. fairness for each touch / notouch pair of the same policy and seed (docs/PROTOCOL.md §6,
   §10.22): both runs present; the same steps, batch size, configuration hash (which leaves
   out only the input shapes, dataset location, seed and output names), policy arguments,
   GPU name set and software versions;
5. each run's dataset folder hash (from its own metrics, else from the Colab bundle check)
   equal to ``folder_sha256`` in the local ``data/manifest.json`` (``--manifest``).

Then copies ``runs/<run>/`` (recreating ``checkpoints/last``) and ``results/train/<run>.json``
under ``--dest`` and writes ``<dest>/results/train/colab_import.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tarfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    REPO_ROOT,
    SHA256SUMS_NAME,
    atomic_write_json,
    iter_tree_files,
    parse_run_name,
    read_sha256sums,
    sha256_file,
    utc_now,
)

PACK_MANIFEST = "PACK_MANIFEST.json"
LAST_MARKER = "last.txt"
VERSION_KEYS = ("torch_version", "cuda_version", "cudnn_version", "lerobot_version", "framework")
PAIR_EQUAL_KEYS = ("steps", "batch_size", "config_hash", "policy_cli_args", "device", "fast_data")


def safe_extract(tar_path: Path, dest: Path) -> list[str]:
    """Extract regular files only; refuse absolute paths, ``..``, links and devices."""
    names = []
    with tarfile.open(tar_path, "r:gz") as tar:
        members = tar.getmembers()
        for m in members:
            p = PurePosixPath(m.name)
            if p.is_absolute() or ".." in p.parts or not m.name:
                raise ValueError(f"unsafe path in archive: {m.name!r}")
            if not (m.isfile() or m.isdir()):
                raise ValueError(f"archive member is not a regular file: {m.name!r}")
        for m in members:
            if m.isdir():
                continue
            target = dest / m.name
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(m)
            assert src is not None
            with open(target, "wb") as fh:
                shutil.copyfileobj(src, fh)
            names.append(m.name)
    return names


def gpu_set(metrics: dict) -> list[str]:
    names = {metrics.get("gpu_name")}
    for s in metrics.get("sessions") or []:
        if isinstance(s, dict) and s.get("gpu_name"):
            names.add(s["gpu_name"])
    return sorted(str(n) for n in names)


def local_dataset_hashes(manifest_path: Path) -> dict[str, str]:
    """``{dataset folder name: folder_sha256}`` from a local manifest."""
    if not manifest_path.is_file():
        return {}
    content = json.loads(manifest_path.read_text())
    return {Path(v["root"]).name: v.get("folder_sha256") for v in (content.get("datasets") or {}).values()}


def colab_dataset_hash(metrics: dict, bundle_verify: dict | None) -> tuple[str | None, str]:
    check = metrics.get("dataset_folder_check") or {}
    if check.get("checked") and check.get("folder_sha256"):
        return check["folder_sha256"], "train_metrics.dataset_folder_check"
    root = Path(str(metrics.get("dataset_root", ""))).name
    for d in (bundle_verify or {}).get("datasets", []):
        if Path(d["root"]).name == root and d.get("ok"):
            return d.get("actual"), "bundle_verify.json (checked on Colab before training)"
    return None, "none"


def fast_data_problems(metrics: dict[str, dict]) -> list[str]:
    """docs/PROTOCOL.md §10.27: the fast data path is used for all runs or for none, so for every
    session of every run. Problems found (empty = consistent); these are never overridable."""
    problems: list[str] = []
    per_run: dict[str, bool] = {}
    for name, m in sorted(metrics.items()):
        run_flag = m.get("fast_data")
        sessions = m.get("sessions") or []
        if run_flag is None:
            problems.append(f"{name}: metrics do not record fast_data")
            continue
        if not sessions:
            problems.append(f"{name}: metrics record no sessions, so per-session fast_data cannot be checked")
        flags = [s.get("fast_data") for s in sessions]
        if any(v is None for v in flags):
            problems.append(f"{name}: a session does not record fast_data ({flags})")
        elif any(bool(v) != bool(run_flag) for v in flags):
            problems.append(f"{name}: mixed fast_data across sessions {flags} (run value {bool(run_flag)})")
        per_run[name] = bool(run_flag)
    if len(set(per_run.values())) > 1:
        problems.append(f"runs disagree on fast_data (all or none): {per_run}")
    return problems


def check_pairs(metrics: dict[str, dict], local_hashes: dict[str, str], bundle_verify: dict | None) -> tuple[list, dict]:
    violations: list[dict] = []
    pairs: dict[tuple, dict] = defaultdict(dict)
    for name, m in metrics.items():
        policy, obs, seed = parse_run_name(name)
        pairs[(policy, seed)][obs] = m
        sha, source = colab_dataset_hash(m, bundle_verify)
        folder = Path(str(m.get("dataset_root", ""))).name
        expected = local_hashes.get(folder)
        if expected is None:
            violations.append({"run": name, "check": "dataset_hash", "detail": f"{folder} not in the local manifest"})
        elif sha != expected:
            violations.append({"run": name, "check": "dataset_hash",
                               "detail": f"{folder}: Colab {str(sha)[:12]} ({source}) vs local {expected[:12]}"})
    pair_report = {}
    for (policy, seed), both in sorted(pairs.items()):
        key = f"{policy}_s{seed}"
        if set(both) != {"touch", "notouch"}:
            violations.append({"pair": key, "check": "unpaired", "detail": f"only {sorted(both)} present"})
            pair_report[key] = {"ok": False, "present": sorted(both)}
            continue
        t, n = both["touch"], both["notouch"]
        diffs = {}
        for k in (*PAIR_EQUAL_KEYS, *VERSION_KEYS):
            if t.get(k) != n.get(k):
                diffs[k] = {"touch": t.get(k), "notouch": n.get(k)}
        if gpu_set(t) != gpu_set(n):
            diffs["gpu_name_set"] = {"touch": gpu_set(t), "notouch": gpu_set(n)}
        for k, v in diffs.items():
            violations.append({"pair": key, "check": k, "detail": v})
        pair_report[key] = {"ok": not diffs, "steps": t.get("steps"), "batch_size": t.get("batch_size"),
                            "config_hash": t.get("config_hash"), "gpu_name_set": gpu_set(t),
                            "n_resumes": {"touch": t.get("n_resumes"), "notouch": n.get("n_resumes")},
                            "differences": diffs}
    return violations, pair_report


def verify_staging(staging: Path, names: list[str]) -> tuple[list[str], dict[str, dict], dict | None, dict]:
    problems: list[str] = []
    manifest = json.loads((staging / PACK_MANIFEST).read_text())
    listed = manifest["files"]
    for rel, digest in listed.items():
        p = staging / rel
        if not p.is_file():
            problems.append(f"{rel}: missing from the archive")
        elif sha256_file(p) != digest:
            problems.append(f"{rel}: sha256 differs from {PACK_MANIFEST}")
    for rel in names:
        if rel != PACK_MANIFEST and rel not in listed:
            problems.append(f"{rel}: not listed in {PACK_MANIFEST}")
    metrics: dict[str, dict] = {}
    for name in manifest["runs"]["finished"]:
        run = staging / "runs" / name
        sums_path = run / SHA256SUMS_NAME
        if not sums_path.is_file():
            problems.append(f"runs/{name}: SHA256SUMS missing")
            continue
        sums = read_sha256sums(sums_path)
        last_path = run / "checkpoints" / LAST_MARKER
        last = last_path.read_text().strip() if last_path.is_file() else None
        if last is None:
            problems.append(f"runs/{name}: checkpoints/{LAST_MARKER} missing")
        for rel, digest in sums.items():
            p = staging / rel
            if p.is_file():
                if sha256_file(p) != digest:
                    problems.append(f"{rel}: sha256 differs from the Colab SHA256SUMS")
            elif last is None or f"/checkpoints/{last}/" in rel or "/checkpoints/" not in rel:
                problems.append(f"{rel}: listed in SHA256SUMS but missing")
        for rel in (p.relative_to(staging).as_posix() for p in iter_tree_files(run)):
            if rel not in sums and rel != f"runs/{name}/{SHA256SUMS_NAME}":
                problems.append(f"{rel}: not covered by SHA256SUMS")
        mpath = run / "train_metrics.json"
        if not mpath.is_file():
            problems.append(f"runs/{name}/train_metrics.json missing")
            continue
        m = json.loads(mpath.read_text())
        metrics[name] = m
        if last is not None and not (run / "checkpoints" / last / "pretrained_model").is_dir():
            problems.append(f"runs/{name}: final checkpoint {last} missing")
        if last is not None and int(last) != m.get("steps"):
            problems.append(f"runs/{name}: final checkpoint {last} is not step {m.get('steps')}")
        if not name.startswith("_"):
            result = staging / "results" / "train" / f"{name}.json"
            if not result.is_file():
                problems.append(f"results/train/{name}.json missing")
            elif sha256_file(result) != sha256_file(mpath):
                problems.append(f"results/train/{name}.json differs from runs/{name}/train_metrics.json")
    bv_path = staging / "bundle_verify.json"
    bundle_verify = json.loads(bv_path.read_text()) if bv_path.is_file() else None
    return problems, metrics, bundle_verify, manifest


def copy_in(staging: Path, dest: Path, names: list[str], overwrite: bool) -> list[str]:
    copied = []
    for name in names:
        src, dst = staging / "runs" / name, dest / "runs" / name
        if dst.exists():
            if not overwrite:
                raise FileExistsError(f"{dst} exists (pass --overwrite to replace it)")
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        last = (dst / "checkpoints" / LAST_MARKER).read_text().strip()
        link = dst / "checkpoints" / "last"
        try:
            link.symlink_to(last)
        except OSError:
            shutil.copytree(dst / "checkpoints" / last, link)
        copied.append(dst.as_posix())
        result = staging / "results" / "train" / f"{name}.json"
        if result.is_file():
            out = dest / "results" / "train" / f"{name}.json"
            if out.exists() and not overwrite:
                raise FileExistsError(f"{out} exists (pass --overwrite to replace it)")
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(result, out)
            copied.append(out.as_posix())
    return copied


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tar", required=True)
    p.add_argument("--sha256", default=None, help="default: <tar without .tar.gz>.sha256")
    p.add_argument("--dest", default=str(REPO_ROOT), help="repository root to import into (default: this repo)")
    p.add_argument("--manifest", default=None, help="local dataset manifest (default <dest>/data/manifest.json)")
    p.add_argument("--staging", default=None, help="extraction folder (default <dest>/colab_returns/staging-<time>)")
    p.add_argument("--allow_mismatch", action="store_true", help="import despite violations; record them")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)
    tar = Path(args.tar).resolve()
    dest = Path(args.dest).resolve()
    sha_file = Path(args.sha256) if args.sha256 else tar.with_name(tar.name.replace(".tar.gz", "") + ".sha256")
    manifest_path = Path(args.manifest) if args.manifest else dest / "data" / "manifest.json"
    stamp = utc_now().replace(":", "").replace("-", "")
    staging = Path(args.staging) if args.staging else dest / "colab_returns" / f"staging-{stamp}"
    report: dict[str, Any] = {"imported_utc": utc_now(), "tar": tar.as_posix(), "staging": staging.as_posix(),
                              "local_manifest": manifest_path.as_posix()}

    def refuse(msg: str, code: int = 1) -> int:
        report.update(ok=False, refused=msg)
        staging.mkdir(parents=True, exist_ok=True)
        atomic_write_json(staging / "import_report.json", report)
        print(f"[import_results] REFUSED: {msg}", file=sys.stderr)
        return code

    expected = sha_file.read_text().split()[0] if sha_file.is_file() else None
    actual = sha256_file(tar)
    report["tar_sha256"] = {"expected": expected, "actual": actual, "ok": expected == actual}
    report["runs"] = []
    # True only once the tarball, PACK_MANIFEST and every run's Colab SHA256SUMS all match.
    report["all_hashes_ok"] = False
    if expected != actual:
        return refuse(f"tarball sha256 {actual[:12]} differs from {str(expected)[:12]} ({sha_file})")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        names = safe_extract(tar, staging)
    except (ValueError, tarfile.TarError) as exc:
        return refuse(str(exc))
    problems, metrics, bundle_verify, pack_manifest = verify_staging(staging, names)
    report["integrity_problems"] = problems
    report["all_hashes_ok"] = not problems
    if problems:
        return refuse(f"{len(problems)} integrity problem(s), e.g. {problems[0]}")  # never overridable
    fast_problems = fast_data_problems(metrics)
    report["fast_data_problems"] = fast_problems
    if fast_problems:  # never overridable (docs/PROTOCOL.md §10.27: all runs or none)
        for prob in fast_problems:
            print(f"  - {prob}", file=sys.stderr)
        return refuse(f"fast data path not all-or-none: {fast_problems[0]}")
    local_hashes = local_dataset_hashes(manifest_path)
    violations, pairs = check_pairs(metrics, local_hashes, bundle_verify)
    all_gpus = sorted({g for m in metrics.values() for g in gpu_set(m)})
    report.update(runs=sorted(metrics), pairs=pairs, fairness_violations=violations, gpu_names_all_runs=all_gpus,
                  one_gpu_type_for_all_runs=len(all_gpus) == 1, n_resumes={n: m.get("n_resumes")
                                                                            for n, m in metrics.items()},
                  pack_created_utc=pack_manifest.get("created_utc"),
                  runs_left_out_on_colab=pack_manifest["runs"].get("left_out", []))
    if violations and not args.allow_mismatch:
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return refuse(f"{len(violations)} fairness violation(s); pass --allow_mismatch to import and record them")
    if violations:
        report["mismatches_for_readme"] = violations
    try:
        report["copied"] = copy_in(staging, dest, sorted(metrics), args.overwrite)
    except FileExistsError as exc:
        return refuse(str(exc))
    report["ok"] = True
    report["allow_mismatch_used"] = bool(violations)
    atomic_write_json(dest / "results" / "train" / "colab_import.json", report)
    print(f"[import_results] imported {len(metrics)} run(s) into {dest}; "
          f"{len(violations)} recorded mismatch(es); report results/train/colab_import.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
