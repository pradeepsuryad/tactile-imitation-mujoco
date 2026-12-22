"""Pack the Colab training outputs for the trip home: ``colab_out.tar.gz`` and ``colab_out.sha256``.

Usage (on Colab)::

    python scripts/colab/pack_outputs.py --out /content/drive/MyDrive/tactile-il/out

Holds, with paths relative to ``--out``:
- ``results/train/*.json`` of finished runs;
- per finished run (one with ``SHA256SUMS``): ``runs/<run>/`` without the intermediate
  checkpoints (only the final checkpoint, the one ``checkpoints/last.txt`` names), unless
  ``--include_intermediate``;
- ``logs/``, ``queue.log``, ``queue_status.json``, ``queue_config.json``, ``bundle_verify.json`` and
  any benchmark JSON at the top of ``--out``;
- ``PACK_MANIFEST.json``: the sha256 of every packed file and the list of runs.

Every finished run is checked against its ``SHA256SUMS`` before packing; a mismatch stops the
pack. Unfinished runs are left out (listed in the manifest).
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SHA256SUMS_NAME, iter_tree_files, read_sha256sums, sha256_file, utc_now  # noqa: E402

PACK_MANIFEST = "PACK_MANIFEST.json"
TOP_FILES = ("queue.log", "queue_status.json", "queue_config.json", "bundle_verify.json", "queue_stdout.log")
LAST_MARKER = "last.txt"


def run_files(out: Path, run_dir: Path, include_intermediate: bool) -> list[Path]:
    last = (run_dir / "checkpoints" / LAST_MARKER).read_text().strip()
    files = []
    for p in iter_tree_files(run_dir):
        rel = p.relative_to(run_dir)
        if rel.name.startswith(".") and rel.name.endswith(".part"):
            continue
        if rel.parts[0] == "checkpoints" and len(rel.parts) > 2 and rel.parts[1] != last and not include_intermediate:
            continue
        files.append(p)
    return files


def collect(out: Path, include_intermediate: bool) -> tuple[list[Path], dict]:
    files: list[Path] = []
    runs_info: dict = {"finished": [], "left_out": []}
    problems = []
    for run_dir in sorted((out / "runs").iterdir()) if (out / "runs").is_dir() else []:
        if not run_dir.is_dir():
            continue
        sums_path = run_dir / SHA256SUMS_NAME
        if not sums_path.is_file():
            runs_info["left_out"].append({"run": run_dir.name, "reason": "not finished (no SHA256SUMS)"})
            continue
        sums = read_sha256sums(sums_path)
        for rel, digest in sums.items():
            path = out / rel
            if not path.is_file():
                if "/checkpoints/" in rel and not include_intermediate:
                    last = (run_dir / "checkpoints" / LAST_MARKER).read_text().strip()
                    if f"/checkpoints/{last}/" not in rel:
                        continue
                problems.append(f"{rel}: missing")
            elif sha256_file(path) != digest:
                problems.append(f"{rel}: sha256 differs from SHA256SUMS")
        files += run_files(out, run_dir, include_intermediate)
        result = out / "results" / "train" / f"{run_dir.name}.json"
        if result.is_file():
            files.append(result)
        runs_info["finished"].append(run_dir.name)
    if problems:
        raise ValueError("outputs do not match their SHA256SUMS:\n  " + "\n  ".join(problems[:30]))
    files += [p for p in iter_tree_files(out / "logs")] if (out / "logs").is_dir() else []
    files += [out / n for n in TOP_FILES if (out / n).is_file()]
    files += sorted(p for p in out.glob("bench*.json") if p.is_file())
    return sorted(set(files)), runs_info


def _add(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size, info.mtime, info.mode = len(data), 0, 0o644
    tar.addfile(info, io.BytesIO(data))


def pack(out: Path, dest: Path, include_intermediate: bool) -> dict:
    files, runs_info = collect(out, include_intermediate)
    hashes = {p.relative_to(out).as_posix(): sha256_file(p) for p in files}
    manifest = {"created_utc": utc_now(), "source": out.as_posix(), "include_intermediate": include_intermediate,
                "runs": runs_info, "files": hashes}
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for rel in sorted(hashes):
            _add(tar, rel, (out / rel).read_bytes())
        _add(tar, PACK_MANIFEST, (json.dumps(manifest, indent=2) + "\n").encode())
    tmp.replace(dest)
    digest = sha256_file(dest)
    sha_path = dest.with_name(dest.name.replace(".tar.gz", "") + ".sha256")
    sha_path.write_text(f"{digest}  {dest.name}\n")
    return {"tar": dest.as_posix(), "sha256": digest, "sha256_file": sha_path.as_posix(), "n_files": len(hashes),
            "bytes": dest.stat().st_size, "runs": runs_info}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="the run_queue output folder")
    p.add_argument("--dest", default=None, help="tarball path (default <out>/colab_out.tar.gz)")
    p.add_argument("--include_intermediate", action="store_true", help="also pack the intermediate checkpoints")
    args = p.parse_args(argv)
    out = Path(args.out).resolve()
    dest = Path(args.dest).resolve() if args.dest else out / "colab_out.tar.gz"
    try:
        summary = pack(out, dest, args.include_intermediate)
    except ValueError as exc:
        print(f"[pack_outputs] refusing: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
