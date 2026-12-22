"""Shared helpers for the Colab tooling (docs/PROTOCOL.md §10.22, §10.26).

Every script in ``scripts/colab/`` is run as a file (``python scripts/colab/<name>.py``),
so this module is imported from the script's own directory. It holds no training logic:
hashing, atomic JSON writes, the fixed run grid, and file selection.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator

REPO_ROOT = Path(__file__).resolve().parents[2]

# docs/PROTOCOL.md §6: policy x obs x seed = 12 runs.
POLICIES = ("act", "diffusion")
OBS_MODES = ("touch", "notouch")
SEEDS = (0, 1, 2)

BUNDLE_MANIFEST_NAME = "BUNDLE_MANIFEST.json"
SHA256SUMS_NAME = "SHA256SUMS"
CHUNK = 1 << 20


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_text(path: str | Path, text: str) -> None:
    """Write via a temporary file and ``os.replace`` so a reader never sees half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: str | Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=False) + "\n")


def run_name(policy: str, obs: str, seed: int) -> str:
    return f"{policy}_{obs}_s{seed}"


def parse_run_name(name: str) -> tuple[str, str, int]:
    """``act_touch_s0`` -> ``("act", "touch", 0)``."""
    parts = name.split("_")
    if len(parts) != 3 or parts[0] not in POLICIES or parts[1] not in OBS_MODES or not parts[2].startswith("s"):
        raise ValueError(f"not a grid run name: {name!r}")
    return parts[0], parts[1], int(parts[2][1:])


def default_grid() -> list[str]:
    """The 12 runs in a fixed order: (seed, policy) groups, touch then notouch in each.

    The order is fixed before any run exists and never depends on any result. Pairs that
    are compared (same policy and seed, touch vs notouch) are adjacent, so they run back to
    back or side by side on the same GPU.
    """
    return [run_name(p, o, s) for s in SEEDS for p in POLICIES for o in OBS_MODES]


def pair_key(name: str) -> tuple[str, int]:
    policy, _, seed = parse_run_name(name)
    return policy, seed


def git_head(root: Path = REPO_ROOT) -> dict[str, Any]:
    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    head = git("rev-parse", "HEAD")
    status = git("status", "--porcelain")
    return {"head": head, "dirty": bool(status) if status is not None else None,
            "n_changed_paths": len(status.splitlines()) if status else 0}


def package_versions(names: Iterable[str]) -> dict[str, str | None]:
    from importlib import metadata

    out: dict[str, str | None] = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    out["python"] = sys.version.split()[0]
    return out


KEY_PACKAGES = (
    "torch", "torchvision", "lerobot", "mujoco", "numpy", "diffusers", "datasets", "huggingface-hub",
    "accelerate", "pyarrow", "pandas", "safetensors", "draccus", "einops", "torchcodec", "av",
)


def iter_tree_files(root: Path) -> Iterator[Path]:
    """Every regular file under ``root`` (symlinks are not followed and not listed)."""
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            if p.is_symlink() or not p.is_file():
                continue
            yield p


def write_sha256sums(path: Path, base: Path, files: Iterable[Path]) -> dict[str, str]:
    """Write ``sha256sum``-compatible lines (``<hash>  <path relative to base>``)."""
    entries = {f.relative_to(base).as_posix(): sha256_file(f) for f in files}
    lines = [f"{h}  {rel}" for rel, h in sorted(entries.items())]
    atomic_write_text(path, "\n".join(lines) + "\n")
    return entries


def read_sha256sums(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        out[rel.lstrip("*")] = digest
    return out


def train_cli_flags(repo: Path, python: str = sys.executable) -> set[str]:
    """The long options ``policies.train`` accepts (read from its ``--help``)."""
    import re

    out = subprocess.run([python, "-m", "policies.train", "--help"], cwd=repo, capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": str(repo)}, timeout=300)
    return set(re.findall(r"(--[a-z_]+)", out.stdout))
