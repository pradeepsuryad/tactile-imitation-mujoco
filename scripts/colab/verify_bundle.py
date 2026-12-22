"""Verify an extracted Colab bundle: every file hash and every dataset folder hash.

Usage (on Colab, after extracting the bundle into ROOT)::

    python ROOT/scripts/colab/verify_bundle.py --root ROOT [--tar colab_bundle.tar.gz --tar_sha256 colab_bundle.sha256]

Checks, all of which must pass (exit code 0; any failure exits 1):
1. optionally, the tarball's sha256 against ``colab_bundle.sha256``;
2. every file listed in ``BUNDLE_MANIFEST.json`` exists with the listed sha256;
3. no unlisted file exists outside the folders that training creates (runs/, results/, logs/,
   colab_progress/, caches);
4. every dataset folder hashes, with ``data.build_datasets.folder_sha256`` (the function the
   dataset builder and ``policies.train`` use), to the ``folder_sha256`` in its manifest, and
   the manifest in the bundle agrees with the value copied into ``BUNDLE_MANIFEST.json``.

Writes the report to ``--report`` (default ``ROOT/bundle_verify.json``).
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BUNDLE_MANIFEST_NAME, atomic_write_json, iter_tree_files, sha256_file, utc_now  # noqa: E402

# Created by training or by Python, never shipped; ignored when looking for unlisted files.
RUNTIME_TOP = {"runs", "results", "logs", "colab_progress", "colab_logs", ".pytest_cache"}
RUNTIME_PARTS = {"__pycache__"}
REPORT_NAMES = {"bundle_verify.json"}


def load_folder_sha256(root: Path):
    """``data.build_datasets.folder_sha256`` imported from the bundle itself."""
    sys.path.insert(0, str(root))
    try:
        module = importlib.import_module("data.build_datasets")
    finally:
        sys.path.remove(str(root))
    return module.folder_sha256


def verify(root: Path, tar: Path | None = None, tar_sha256: Path | None = None) -> dict:
    root = root.resolve()
    problems: list[str] = []
    report: dict = {"root": root.as_posix(), "checked_utc": utc_now()}

    if tar is not None:
        if tar_sha256 is None:
            problems.append("--tar given without --tar_sha256")
        else:
            expected = Path(tar_sha256).read_text().split()[0]
            actual = sha256_file(tar)
            report["tar"] = {"path": Path(tar).as_posix(), "expected": expected, "actual": actual,
                             "ok": expected == actual}
            if expected != actual:
                problems.append(f"tarball sha256 {actual[:12]} differs from {expected[:12]}")

    manifest_path = root / BUNDLE_MANIFEST_NAME
    if not manifest_path.is_file():
        problems.append(f"{BUNDLE_MANIFEST_NAME} missing")
        report.update(ok=False, problems=problems)
        return report
    manifest = json.loads(manifest_path.read_text())
    report["bundle_created_utc"] = manifest.get("created_utc")
    report["bundle_git"] = manifest.get("git")

    listed = manifest["files"]
    bad_files = []
    for rel, expected in sorted(listed.items()):
        path = root / rel
        if not path.is_file():
            bad_files.append({"path": rel, "problem": "missing"})
            continue
        actual = sha256_file(path)
        if actual != expected:
            bad_files.append({"path": rel, "problem": "sha256 mismatch", "expected": expected, "actual": actual})
    for item in bad_files:
        problems.append(f"{item['path']}: {item['problem']}")
    report["files"] = {"n_listed": len(listed), "n_bad": len(bad_files), "bad": bad_files}

    unlisted = []
    for path in iter_tree_files(root):
        rel = path.relative_to(root).as_posix()
        parts = Path(rel).parts
        if rel == BUNDLE_MANIFEST_NAME or rel in REPORT_NAMES or parts[0] in RUNTIME_TOP:
            continue
        if any(p in RUNTIME_PARTS for p in parts):
            continue
        if rel not in listed:
            unlisted.append(rel)
    for rel in unlisted:
        problems.append(f"{rel}: not listed in {BUNDLE_MANIFEST_NAME}")
    report["unlisted_files"] = unlisted

    datasets = []
    try:
        folder_sha256 = load_folder_sha256(root)
    except Exception as exc:  # noqa: BLE001 - reported as a failure
        problems.append(f"cannot import data.build_datasets.folder_sha256: {type(exc).__name__}: {exc}")
        folder_sha256 = None
    for entry in manifest.get("datasets", []):
        result = {"root": entry["root"], "expected": entry["folder_sha256"], "manifest": entry["manifest"]}
        source = root / entry["manifest"]
        in_manifest = None
        if source.is_file():
            for info in (json.loads(source.read_text()).get("datasets") or {}).values():
                if Path(info["root"]).as_posix() == entry["root"]:
                    in_manifest = info.get("folder_sha256")
        result["manifest_value"] = in_manifest
        if in_manifest != entry["folder_sha256"]:
            problems.append(f"{entry['root']}: {entry['manifest']} says {str(in_manifest)[:12]}, "
                            f"{BUNDLE_MANIFEST_NAME} says {entry['folder_sha256'][:12]}")
        if folder_sha256 is not None:
            if (root / entry["root"]).is_dir():
                result["actual"] = folder_sha256(root / entry["root"])
            else:
                result["actual"] = None
            if result["actual"] != entry["folder_sha256"]:
                problems.append(f"{entry['root']}: folder_sha256 {str(result['actual'])[:12]} differs from "
                                f"{entry['folder_sha256'][:12]}")
        result["ok"] = result.get("actual") == entry["folder_sha256"] == in_manifest
        datasets.append(result)
    report["datasets"] = datasets
    report["problems"] = problems
    report["ok"] = not problems
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[2]), help="extracted bundle root")
    parser.add_argument("--tar", default=None, help="also check this tarball against --tar_sha256")
    parser.add_argument("--tar_sha256", default=None)
    parser.add_argument("--report", default=None, help="report path (default ROOT/bundle_verify.json)")
    args = parser.parse_args(argv)
    root = Path(args.root)
    report = verify(root, Path(args.tar) if args.tar else None, Path(args.tar_sha256) if args.tar_sha256 else None)
    atomic_write_json(Path(args.report) if args.report else root / "bundle_verify.json", report)
    n = report.get("files", {}).get("n_listed", 0)
    if report["ok"]:
        print(f"[verify_bundle] OK: {n} files and {len(report['datasets'])} dataset folders match")
        return 0
    print(f"[verify_bundle] FAILED with {len(report['problems'])} problem(s):", file=sys.stderr)
    for line in report["problems"][:50]:
        print(f"  - {line}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
