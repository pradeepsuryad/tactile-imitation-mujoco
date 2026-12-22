"""Report text for the Colab era (docs/PROTOCOL.md §10.22 to §10.27), on the synthetic fixtures.

Every line checked here is built from files: results/train/*.json, results/train/colab_import.json,
results/sim/gripper_decision.json, the manifest and summary.json. Copies of the fixtures are edited
under runs/_scratch/ (the report guard allows synthetic output only there).
"""
from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import pytest

from tests.helpers import require

REPO = Path(__file__).resolve().parents[1]
FIX = REPO / "analysis" / "fixtures"


@pytest.fixture(scope="module")
def fixture_base(tmp_path_factory):
    """One copy of the fixtures on the local temp disk (copying from a Windows mount per test is slow)."""
    if not (FIX / "results" / "train" / "colab_import.json").exists():
        pytest.skip("fixtures predate the Colab fields; run python -m analysis.make_fixtures")
    base = tmp_path_factory.mktemp("fixture_base")
    shutil.copytree(FIX / "results", base / "results")
    shutil.copytree(FIX / "data", base / "data")
    return base


@pytest.fixture()
def fixture_copy(fixture_base, tmp_path):
    shutil.copytree(fixture_base / "results", tmp_path / "results")
    shutil.copytree(fixture_base / "data", tmp_path / "data")
    return tmp_path


def _inputs(root: Path):
    load = require("analysis.load")
    return load.load_inputs(root / "results", root / "data", root / "traces")


def _texts(root: Path):
    report = require("analysis.report")
    claims = require("analysis.claims")
    inp = _inputs(root)
    c = claims.Claims()
    compute = "\n".join(report.compute_section(inp, c))
    devs = "\n".join(report.contract_deviations(inp, c))
    return inp, compute, devs


def _edit_train(root: Path, fn) -> None:
    for p in sorted((root / "results" / "train").glob("*.json")):
        if p.name == "colab_import.json":
            continue
        d = json.loads(p.read_text())
        fn(d)
        p.write_text(json.dumps(d))


def test_colab_import_is_not_a_training_run(fixture_copy):
    inp = _inputs(fixture_copy)
    assert len(inp.train) == 12 and all(t.get("run") for t in inp.train)
    assert inp.colab_import is not None and inp.gripper_decision is not None


def test_compute_section_lists_gpu_versions_resumes_and_steps(fixture_copy):
    inp, compute, devs = _texts(fixture_copy)
    assert "## Compute" in compute and "SYNTHETIC-GPU" in compute
    for t in inp.train:
        assert f"`{t['run']}`" in compute
    assert "`2.14.1+cu126`" in compute and "`2.15.0+cpu`" in compute
    assert "Resumes (`n_resumes`)" in compute and "WSL2" in compute
    assert inp.problems == []


def test_deviation_lines_from_files(fixture_copy):
    _inp, _compute, devs = _texts(fixture_copy)
    for sec in ("§10.22", "§10.23", "§10.24", "§10.25", "§10.27"):
        assert sec in devs, sec
    assert "PyTorch version differs" in devs           # 2.14.1 on Colab vs 2.15.0 locally in the fixtures


def test_no_version_line_when_versions_match(fixture_copy):
    _edit_train(fixture_copy, lambda d: d.update(torch_version="2.15.0+cu126"))
    _inp, _c, devs = _texts(fixture_copy)
    assert "PyTorch version differs" not in devs        # same version, different build tag


def test_unfair_pair_is_listed(fixture_copy):
    p = fixture_copy / "results" / "train" / "act_touch_s1.json"
    d = json.loads(p.read_text())
    d["gpu_name"] = "OTHER-GPU"
    p.write_text(json.dumps(d))
    _inp, _c, devs = _texts(fixture_copy)
    assert "More than one GPU type" in devs and "`gpu_name` (`OTHER-GPU` vs `SYNTHETIC-GPU`)" in devs


def test_missing_gripper_decision_is_a_problem(fixture_copy):
    (fixture_copy / "results" / "sim" / "gripper_decision.json").unlink()
    inp, _c, devs = _texts(fixture_copy)
    assert "§10.23" not in devs
    assert any("gripper_decision.json is missing" in p for p in inp.problems)


def test_adopted_gripper_is_described(fixture_copy):
    (fixture_copy / "results" / "sim" / "gripper_decision.json").write_text(json.dumps({"synthetic": True, "adopted": True}))
    _inp, _c, devs = _texts(fixture_copy)
    assert "Gripper model changed" in devs and "Grasp spikes disclosed" not in devs


def test_gpu_run_missing_from_colab_import_is_a_problem(fixture_copy):
    p = fixture_copy / "results" / "train" / "colab_import.json"
    d = json.loads(p.read_text())
    d["runs"] = d["runs"][1:]
    p.write_text(json.dumps(d))
    inp, _c, _d = _texts(fixture_copy)
    assert any("does not list the GPU runs" in x for x in inp.problems)


def test_partial_fast_data_path_is_a_problem(fixture_copy):
    p = fixture_copy / "results" / "train" / "act_touch_s0.json"
    d = json.loads(p.read_text())
    d["fast_data"] = False
    p.write_text(json.dumps(d))
    inp, _c, _d = _texts(fixture_copy)
    assert any("all or none" in x for x in inp.problems)


def test_cpu_runs_give_no_colab_lines(fixture_copy):
    _edit_train(fixture_copy, lambda d: d.update(device="cpu", gpu_name=None, fast_data=False))
    (fixture_copy / "results" / "train" / "colab_import.json").unlink()
    inp, compute, devs = _texts(fixture_copy)
    assert "Colab" not in devs and "Google Colab" not in compute
    assert not any("colab_import" in x for x in inp.problems)


def test_fixture_report_strict_passes_and_fails_without_gripper_decision(fixture_copy):
    mr = require("analysis.make_report")
    out = REPO / "runs" / "_scratch" / "report_tests" / f"test_{uuid.uuid4().hex[:8]}"  # the guard allows only here
    args = ["--results_dir", str(fixture_copy / "results"), "--data_dir", str(fixture_copy / "data"),
            "--traces_dir", str(FIX / "traces"), "--video", "none", "--strict", "--out_dir", str(out)]
    assert mr.main(args) == 0
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "## Compute" in readme and "Mean peak wrist force, sustained" in readme
    (fixture_copy / "results" / "sim" / "gripper_decision.json").unlink()
    try:
        assert mr.main(args) == 4
    finally:
        shutil.rmtree(out, ignore_errors=True)
