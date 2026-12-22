"""`eval.recompute_check --no_checkpoints`: usable without trained checkpoints, strict by default."""
from pathlib import Path

import pytest

from eval import recompute_check as rc

RESULTS = Path(__file__).resolve().parents[1] / "results"
pytestmark = pytest.mark.skipif(not (RESULTS / "summary.json").is_file(), reason="no results yet")


def test_missing_checkpoints_are_refused_unless_opted_out(tmp_path, capsys):
    base = ["--out_dir", str(RESULTS), "--runs_dir", str(tmp_path)]
    assert rc.main(base) == 1
    assert "REFUSED" in capsys.readouterr().err
    assert rc.main(base + ["--no_checkpoints"]) == 0
    assert "NOT compared" in capsys.readouterr().out


def test_no_checkpoints_still_catches_a_changed_record(tmp_path):
    import shutil
    shutil.copytree(RESULTS / "eval", tmp_path / "eval")
    shutil.copy(RESULTS / "summary.json", tmp_path / "summary.json")
    path = tmp_path / "eval" / "diffusion_touch_s0_sigma2.jsonl"
    text = path.read_text(encoding="utf-8")
    assert '"success": true' in text
    path.write_text(text.replace('"success": true', '"success": false', 1), encoding="utf-8")
    assert rc.main(["--out_dir", str(tmp_path), "--no_checkpoints"]) == 1
