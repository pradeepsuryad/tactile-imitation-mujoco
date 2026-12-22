"""Build the Colab training bundle: ``dist/colab_bundle.tar.gz`` and ``dist/colab_bundle.sha256``.

Usage, from the repository root::

    python scripts/colab/make_bundle.py [--include_synth] [--out_dir dist]

Contents:
- code: the source files the training path imports, found by following the imports of
  ``policies/train.py`` and the two policy configs it loads by name (plus ``scripts/colab/``
  and ``colab/``, which run on Colab), and ``requirements.txt``, ``requirements-lock.txt`` and
  ``pytest.ini``. Code is taken from the files git tracks (``git ls-files``) only, so an
  untracked or ignored file can never enter the bundle; an imported file that git does not
  track stops the build (commit it first);
- data: ``data/manifest.json`` and every dataset folder it lists (with ``--include_synth`` also
  the ``data/lerobot/_synth*`` datasets and their manifests). These are the only files allowed
  in the bundle that git does not track;
- ``BUNDLE_MANIFEST.json``: the sha256 of every file, each dataset's ``folder_sha256`` copied
  from its manifest, local package versions, the git HEAD and the creation time.

A final check fails the build if any file is neither tracked nor part of a listed dataset.
Caches, bytecode and ``_synth*`` (unless ``--include_synth``) are skipped.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    BUNDLE_MANIFEST_NAME,
    KEY_PACKAGES,
    REPO_ROOT,
    git_head,
    iter_tree_files,
    package_versions,
    sha256_file,
    utc_now,
)

# Entry points of the training path. The policy configs are imported by name
# (importlib.import_module(f"policies.{policy}.config")), so they are listed here.
SEED_MODULES = ("policies/train.py", "policies/act/config.py", "policies/diffusion/config.py")
EXTRA_FILES = ("requirements.txt", "requirements-lock.txt", "pytest.ini")
EXTRA_DIRS = ("scripts/colab", "colab")
PROJECT_MANIFEST = "data/manifest.json"
SYNTH_MANIFEST_GLOB = "data/lerobot/_synth*manifest.json"

# Generated folders, skipped even if a file in them were tracked.
EXCLUDED_TOP = {"runs", "logs", "results", ".git", "dist", "colab_returns", "outputs", "wandb", "third_party", ".venv"}
EXCLUDED_PARTS = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".mypy_cache", ".ruff_cache"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo"}


def is_excluded(rel: str, include_synth: bool) -> str | None:
    """Reason a repo-relative path must not enter the bundle, or ``None``."""
    parts = Path(rel).parts
    if parts[0] in EXCLUDED_TOP:
        return f"top-level {parts[0]}/"
    if any(p in EXCLUDED_PARTS for p in parts):
        return "cache"
    if Path(rel).suffix in EXCLUDED_SUFFIXES:
        return "bytecode"
    if not include_synth and any(p.startswith("_synth") for p in parts):
        return "_synth (pass --include_synth)"
    return None


def _module_file(root: Path, dotted: str) -> Path | None:
    base = root.joinpath(*dotted.split("."))
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    return None


def _package_inits(root: Path, dotted: str) -> list[Path]:
    parts = dotted.split(".")
    out = []
    for i in range(1, len(parts) + 1):
        init = root.joinpath(*parts[:i]) / "__init__.py"
        if init.is_file():
            out.append(init)
    return out


def imported_modules(path: Path, root: Path) -> set[str]:
    """Dotted names of every module imported anywhere in ``path`` (module level and inside
    functions), with relative imports resolved."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    rel = path.relative_to(root).with_suffix("")
    package = list(rel.parts[:-1]) if rel.name != "__init__" else list(rel.parts[:-1])
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[: len(package) - (node.level - 1)] if node.level > 1 else package
                mod = ".".join([*base, *(node.module.split(".") if node.module else [])])
            else:
                mod = node.module or ""
            if not mod or mod == "__future__":
                continue
            names.add(mod)
            names.update(f"{mod}.{alias.name}" for alias in node.names)  # submodules imported by name
    return names


def import_closure(root: Path, seeds: list[Path]) -> list[Path]:
    """Project files reachable from ``seeds`` through imports (third-party modules ignored)."""
    todo = list(seeds)
    seen: set[Path] = set()
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        for dotted in imported_modules(path, root):
            target = _module_file(root, dotted)
            if target is None:
                continue
            for p in [*_package_inits(root, dotted), target]:
                if p not in seen:
                    todo.append(p)
    return sorted(seen)


def dataset_entries(root: Path, include_synth: bool) -> tuple[list[dict], list[Path]]:
    """Dataset folders to ship with their manifest's ``folder_sha256``, and the manifests."""
    manifests: list[Path] = []
    if (root / PROJECT_MANIFEST).is_file():
        manifests.append(root / PROJECT_MANIFEST)
    elif not include_synth:
        raise FileNotFoundError(f"{PROJECT_MANIFEST} does not exist: build the datasets first "
                                "(or pass --include_synth for a code-test bundle)")
    if include_synth:
        manifests += sorted(root.glob(SYNTH_MANIFEST_GLOB))
    entries: list[dict] = []
    for manifest in manifests:
        content = json.loads(manifest.read_text())
        for variant, info in (content.get("datasets") or {}).items():
            folder = root / info["root"]
            if not folder.is_dir():
                raise FileNotFoundError(f"{manifest.relative_to(root)} lists {info['root']}, which does not exist")
            if not info.get("folder_sha256"):
                raise ValueError(f"{manifest.relative_to(root)}: dataset {variant} has no folder_sha256")
            entries.append({
                "name": folder.name,
                "variant": variant,
                "root": Path(info["root"]).as_posix(),
                "folder_sha256": info["folder_sha256"],
                "manifest": manifest.relative_to(root).as_posix(),
                "format": content.get("format"),
                "synthetic": bool(content.get("synthetic", folder.name.startswith("_"))),
            })
    return entries, manifests


def tracked_files(root: Path) -> set[str]:
    """Repo-relative paths git tracks under ``root`` (``git ls-files``). Raises if ``root`` is not a git work tree."""
    try:
        out = subprocess.run(["git", "-c", "core.quotepath=off", "ls-files", "-z"], cwd=root, capture_output=True,
                             timeout=60, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"cannot list the files git tracks in {root} ({exc}); the bundle is built from tracked files only")
    return {p for p in out.stdout.decode("utf-8").split("\0") if p}


def collect_files(root: Path, include_synth: bool) -> tuple[list[str], list[dict], list[dict]]:
    """Repo-relative paths to ship, the dataset entries, and the paths skipped with a reason."""
    tracked = tracked_files(root)
    rel = lambda p: p.relative_to(root).as_posix()  # noqa: E731
    closure = set(import_closure(root, [root / s for s in SEED_MODULES]))
    closure |= set(import_closure(root, [p for p in (root / "scripts" / "colab").glob("*.py") if rel(p) in tracked]))
    untracked_imports = sorted(rel(p) for p in closure if rel(p) not in tracked and not is_excluded(rel(p), include_synth))
    if untracked_imports:
        raise ValueError("the training path imports files git does not track (commit them first): "
                         + ", ".join(untracked_imports))
    code: set[str] = {rel(p) for p in closure}
    for d in EXTRA_DIRS:
        code |= {t for t in tracked if t.startswith(d.rstrip("/") + "/")}
    code |= {f for f in EXTRA_FILES if f in tracked}
    datasets, manifests = dataset_entries(root, include_synth)
    data: set[str] = {rel(m) for m in manifests}
    for entry in datasets:
        data |= {rel(p) for p in iter_tree_files(root / entry["root"])}
    files, skipped = [], []
    for path in sorted(code | data):
        reason = is_excluded(path, include_synth)
        if reason:
            skipped.append({"path": path, "reason": reason})
        else:
            files.append(path)
    # A dataset folder must ship whole, or its folder hash cannot match.
    for entry in datasets:
        if is_excluded(entry["root"] + "/x", include_synth):
            raise ValueError(f"dataset {entry['root']} would be excluded")
    check_only_tracked_or_data(files, tracked, data)
    return files, datasets, skipped


def check_only_tracked_or_data(files: list[str], tracked: set[str], data: set[str]) -> None:
    """Every bundled file is tracked by git or belongs to a listed dataset (or its manifest)."""
    stray = sorted(f for f in files if f not in tracked and f not in data)
    if stray:
        raise ValueError(f"{len(stray)} file(s) are neither tracked by git nor part of a listed dataset: "
                         + ", ".join(stray[:10]))


def _add_bytes(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mtime = 0
    info.mode = 0o644
    tar.addfile(info, io.BytesIO(data))


def build_bundle(root: Path, out_dir: Path, include_synth: bool) -> dict:
    files, datasets, skipped = collect_files(root, include_synth)
    file_hashes = {rel: sha256_file(root / rel) for rel in files}
    manifest = {
        "bundle_format": 1,
        "created_utc": utc_now(),
        "git": git_head(root),
        "include_synth": include_synth,
        "n_files": len(files),
        "total_bytes": sum((root / rel).stat().st_size for rel in files),
        "local_versions": package_versions(KEY_PACKAGES),
        "datasets": datasets,
        "files": file_hashes,
        "excluded_from_closure": skipped,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    tar_path = out_dir / "colab_bundle.tar.gz"
    tmp = tar_path.with_suffix(".tmp")
    # Deterministic archive: sorted entries, mtime 0, no owner names, gzip mtime 0.
    with open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for rel in files:
            _add_bytes(tar, rel, (root / rel).read_bytes())
        _add_bytes(tar, BUNDLE_MANIFEST_NAME, (json.dumps(manifest, indent=2) + "\n").encode())
    tmp.replace(tar_path)
    digest = sha256_file(tar_path)
    (out_dir / "colab_bundle.sha256").write_text(f"{digest}  {tar_path.name}\n")
    return {"tar": tar_path.as_posix(), "sha256": digest, "n_files": len(files),
            "tar_bytes": tar_path.stat().st_size, "datasets": [d["root"] for d in datasets],
            "git": manifest["git"], "include_synth": include_synth}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=str(REPO_ROOT), help="repository root (default: this repo)")
    parser.add_argument("--out_dir", default="dist", help="output folder, relative to --root (default dist/)")
    parser.add_argument("--include_synth", action="store_true", help="also ship the _synth* code-test datasets")
    parser.add_argument("--list", action="store_true", help="print the file list and exit")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    try:
        if args.list:
            files, datasets, skipped = collect_files(root, args.include_synth)
            print("\n".join(files))
            print(json.dumps({"datasets": datasets, "skipped": skipped}, indent=2))
            return 0
        summary = build_bundle(root, root / args.out_dir, args.include_synth)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[make_bundle] {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
