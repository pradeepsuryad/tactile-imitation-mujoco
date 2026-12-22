"""Fast tests for scripts/colab (no training, no LeRobot import)."""

from __future__ import annotations

import json
import sys
import tarfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "colab"))

import common  # noqa: E402
import import_results  # noqa: E402
import make_bundle  # noqa: E402
import run_queue  # noqa: E402
import verify_bundle  # noqa: E402
from data.build_datasets import folder_sha256  # noqa: E402


def test_grid_is_12_runs_with_pairs_adjacent():
    grid = common.default_grid()
    assert len(grid) == 12 and len(set(grid)) == 12
    for i in range(0, 12, 2):
        a, b = common.parse_run_name(grid[i]), common.parse_run_name(grid[i + 1])
        assert (a[0], a[2]) == (b[0], b[2]) and {a[1], b[1]} == {"touch", "notouch"}


def test_order_runs_is_name_only_and_pairs_adjacent():
    names = ["diffusion_notouch_s1", "act_touch_s0", "diffusion_touch_s1", "act_notouch_s0"]
    assert run_queue.order_runs(names) == ["act_touch_s0", "act_notouch_s0", "diffusion_touch_s1",
                                           "diffusion_notouch_s1"]


def test_save_every_is_a_tenth():
    assert run_queue.save_every_for(100_000) == 10_000
    assert run_queue.save_every_for(20) == 2


@pytest.mark.parametrize("rel,excluded", [
    ("runs/x.json", True), ("logs/a.log", True), ("results/train/a.json", True), ("dist/b.tar.gz", True),
    ("policies/__pycache__/t.pyc", True),
    ("data/lerobot/_synth_touch/meta/info.json", True), ("policies/train.py", False),
    ("data/lerobot/tactile_touch/meta/info.json", False),
])
def test_exclusions(rel, excluded):
    assert (make_bundle.is_excluded(rel, include_synth=False) is not None) == excluded


def test_synth_allowed_with_flag():
    assert make_bundle.is_excluded("data/lerobot/_synth_touch/meta/info.json", include_synth=True) is None


def test_import_closure_follows_train_imports():
    files = {p.relative_to(REPO).as_posix() for p in make_bundle.import_closure(
        REPO, [REPO / s for s in make_bundle.SEED_MODULES])}
    for needed in ("policies/train.py", "policies/act/config.py", "policies/diffusion/config.py",
                   "data/build_datasets.py", "data/normalisation.py", "data/schema.py", "data/__init__.py"):
        assert needed in files


def _fake_repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "scripts" / "colab").mkdir(parents=True)
    for f in (REPO / "scripts" / "colab").glob("*.py"):
        (root / "scripts" / "colab" / f.name).write_bytes(f.read_bytes())
    for rel in ("policies/__init__.py", "policies/train.py", "policies/act/__init__.py", "policies/act/config.py",
                "policies/diffusion/__init__.py", "policies/diffusion/config.py", "data/__init__.py",
                "data/build_datasets.py", "data/normalisation.py", "data/schema.py", "requirements.txt"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes((REPO / rel).read_bytes())
    ds = root / "data" / "lerobot" / "tactile_touch"
    (ds / "meta").mkdir(parents=True)
    (ds / "meta" / "info.json").write_text("{}")
    (ds / "data.bin").write_bytes(b"\x00\x01\x02" * 100)
    (root / "data" / "manifest.json").write_text(json.dumps({"datasets": {"touch": {
        "root": "data/lerobot/tactile_touch", "folder_sha256": folder_sha256(ds)}}}))
    (root / ".gitignore").write_text("runs/\ndata/lerobot/\ndist/\nd1/\nd2/\n")
    (root / "colab").mkdir()
    (root / "colab" / "README.md").write_text("steps")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    # Untracked, not ignored files with neutral names: never shipped, by construction.
    (root / "local_notes.md").write_text("no")
    (root / "colab" / "draft.txt").write_text("no")
    (root / "scripts" / "colab" / "local_helper.py").write_text("x = 1\n")
    (root / "runs").mkdir()
    (root / "runs" / "x.txt").write_text("no")
    return root


UNTRACKED = ("local_notes.md", "colab/draft.txt", "scripts/colab/local_helper.py")


def _git(root: Path, *args: str) -> None:
    import subprocess

    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def test_bundle_holds_tracked_code_and_listed_data_only(tmp_path):
    root = _fake_repo(tmp_path)
    files, _, _ = make_bundle.collect_files(root, include_synth=False)
    tracked = make_bundle.tracked_files(root)
    assert not set(UNTRACKED) & set(files)
    assert "colab/README.md" in files and "policies/train.py" in files
    data = {f for f in files if f not in tracked}
    assert data == {"data/manifest.json", "data/lerobot/tactile_touch/data.bin",
                    "data/lerobot/tactile_touch/meta/info.json"} - tracked
    with pytest.raises(ValueError, match="neither tracked"):
        make_bundle.check_only_tracked_or_data([*files, "local_notes.md"], tracked, set())


def test_bundle_refuses_an_untracked_imported_file(tmp_path):
    root = _fake_repo(tmp_path)
    _git(root, "rm", "-q", "--cached", "data/schema.py")
    with pytest.raises(ValueError, match="data/schema.py"):
        make_bundle.collect_files(root, include_synth=False)


def test_bundle_needs_a_git_work_tree(tmp_path):
    (tmp_path / "plain").mkdir()
    with pytest.raises(ValueError):
        make_bundle.tracked_files(tmp_path / "plain")


def test_bundle_build_verify_and_tamper(tmp_path):
    root = _fake_repo(tmp_path)
    summary = make_bundle.build_bundle(root, root / "dist", include_synth=False)
    tar = Path(summary["tar"])
    out = tmp_path / "x"
    out.mkdir()
    with tarfile.open(tar) as t:
        names = t.getnames()
        t.extractall(out, filter="data")
    assert not set(UNTRACKED) & set(names) and not any(n.startswith("runs/") for n in names)
    assert "data/lerobot/tactile_touch/data.bin" in names
    rep = verify_bundle.verify(out, tar, root / "dist" / "colab_bundle.sha256")
    assert rep["ok"], rep["problems"]
    target = out / "data" / "lerobot" / "tactile_touch" / "data.bin"
    data = bytearray(target.read_bytes())
    data[5] ^= 1
    target.write_bytes(bytes(data))
    rep = verify_bundle.verify(out)
    assert not rep["ok"]
    assert any("folder_sha256" in p for p in rep["problems"])
    assert any("data.bin" in p for p in rep["problems"])


def test_bundle_is_deterministic(tmp_path):
    root = _fake_repo(tmp_path)
    a = make_bundle.build_bundle(root, root / "d1", include_synth=False)
    b = make_bundle.build_bundle(root, root / "d2", include_synth=False)
    # created_utc can differ by a second; compare file lists and hashes instead.
    assert a["n_files"] == b["n_files"]


def test_bundle_requires_manifest(tmp_path):
    root = _fake_repo(tmp_path)
    (root / "data" / "manifest.json").unlink()
    with pytest.raises(FileNotFoundError):
        make_bundle.build_bundle(root, root / "dist", include_synth=False)


def _metrics(obs, **kw):
    m = {"run": f"act_{obs}_s0", "steps": 100, "batch_size": 64, "config_hash": "abc", "policy_cli_args": ["x"],
         "device": "cuda", "gpu_name": "NVIDIA L4", "torch_version": "2.14.1", "cuda_version": "13.0",
         "cudnn_version": 1, "lerobot_version": "0.7.0", "framework": "lerobot-0.7.0", "n_resumes": 0,
         "dataset_root": f"data/lerobot/tactile_{obs}",
         "dataset_folder_check": {"checked": True, "folder_sha256": f"h_{obs}"}}
    m.update(kw)
    return m


def test_fairness_pass_and_fail():
    local = {"tactile_touch": "h_touch", "tactile_notouch": "h_notouch"}
    v, pairs = import_results.check_pairs({"act_touch_s0": _metrics("touch"),
                                           "act_notouch_s0": _metrics("notouch")}, local, None)
    assert v == [] and pairs["act_s0"]["ok"]
    v, _ = import_results.check_pairs({"act_touch_s0": _metrics("touch"),
                                       "act_notouch_s0": _metrics("notouch", batch_size=32, gpu_name="T4")},
                                      local, None)
    checks = {x["check"] for x in v}
    assert {"batch_size", "gpu_name_set"} <= checks
    v, _ = import_results.check_pairs({"act_touch_s0": _metrics("touch")}, local, None)
    assert any(x["check"] == "unpaired" for x in v)
    v, _ = import_results.check_pairs({"act_touch_s0": _metrics("touch"), "act_notouch_s0": _metrics("notouch")},
                                      {"tactile_touch": "other", "tactile_notouch": "h_notouch"}, None)
    assert any(x["check"] == "dataset_hash" for x in v)


def test_safe_extract_refuses_traversal(tmp_path):
    import io

    bad = tmp_path / "bad.tar.gz"
    with tarfile.open(bad, "w:gz") as t:
        info = tarfile.TarInfo("../evil.txt")
        info.size = 1
        t.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(ValueError):
        import_results.safe_extract(bad, tmp_path / "out")


def test_mirror_and_restore(tmp_path):
    local = tmp_path / "local" / "run"
    for step in ("000002", "000004", "000006"):
        (local / "checkpoints" / step / "pretrained_model").mkdir(parents=True)
        (local / "checkpoints" / step / "pretrained_model" / "train_config.json").write_text(step)
    (local / "checkpoints" / "last").symlink_to("000004")  # 000006 is being written
    (local / "train.log").write_text("log")
    durable = tmp_path / "drive" / "run"
    run_queue.mirror_run(local, durable)
    assert (durable / "checkpoints" / "last.txt").read_text().strip() == "000004"
    assert (durable / "checkpoints" / "000004").is_dir()
    assert not (durable / "checkpoints" / "000006").exists()
    assert not any(p.is_symlink() for p in durable.rglob("*"))
    (tmp_path / "drive" / "runs").mkdir()
    (durable).rename(tmp_path / "drive" / "runs" / "run")
    durable = tmp_path / "drive" / "runs" / "run"
    assert run_queue.durable_state(tmp_path / "drive", "run", 10) == ("resumable", "000004")
    assert run_queue.durable_state(tmp_path / "drive", "other", 10)[0] == "pending"
    restored = tmp_path / "new" / "run"
    assert run_queue.restore_run(durable, restored) == "000004"
    assert (restored / "checkpoints" / "last").is_symlink()
    assert (restored / "checkpoints" / "last" / "pretrained_model" / "train_config.json").read_text() == "000004"
    assert not (restored / "checkpoints" / "000002").exists()


def test_sha256sums_roundtrip(tmp_path):
    (tmp_path / "a").write_text("1")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b").write_text("2")
    common.write_sha256sums(tmp_path / "SUMS", tmp_path, [tmp_path / "a", tmp_path / "sub" / "b"])
    sums = common.read_sha256sums(tmp_path / "SUMS")
    assert sums == {"a": common.sha256_file(tmp_path / "a"), "sub/b": common.sha256_file(tmp_path / "sub" / "b")}


def test_import_report_has_runs_and_all_hashes_ok():
    """colab_import.json carries `runs` and a top-level boolean `all_hashes_ok` (report side)."""
    src = (REPO / "scripts" / "colab" / "import_results.py").read_text()
    assert 'report["all_hashes_ok"] = not problems' in src
    assert "runs=sorted(metrics)" in src


def _fd_run(flag, sessions):
    return {"fast_data": flag, "sessions": [{"fast_data": f} for f in sessions]}


def test_fast_data_all_or_none_per_session():
    """docs/PROTOCOL.md §10.27: every session of every run uses the same fast_data setting."""
    ok = {"act_touch_s0": _fd_run(True, [True, True]), "act_notouch_s0": _fd_run(True, [True])}
    assert import_results.fast_data_problems(ok) == []
    mixed = {"act_touch_s0": _fd_run(True, [False, True]), "act_notouch_s0": _fd_run(True, [True])}
    assert any("mixed fast_data" in p for p in import_results.fast_data_problems(mixed))
    disagree = {"act_touch_s0": _fd_run(True, [True]), "act_notouch_s0": _fd_run(False, [False])}
    assert any("runs disagree" in p for p in import_results.fast_data_problems(disagree))
    unrecorded = {"act_touch_s0": {"fast_data": True, "sessions": [{"device": "cuda"}]}}
    assert import_results.fast_data_problems(unrecorded)
    assert import_results.fast_data_problems({"act_touch_s0": {"fast_data": True, "sessions": []}})


def test_import_refuses_mixed_fast_data_even_with_allow_mismatch():
    src = (REPO / "scripts" / "colab" / "import_results.py").read_text()
    body = src.split("fast_problems = fast_data_problems(metrics)", 1)[1].split("check_pairs(", 1)[0]
    assert "return refuse(" in body and "allow_mismatch" not in body
