"""`policies.train --resume` (docs/PROTOCOL.md §10.22): guards, and an exact-resume check.

The fast tests use a fabricated checkpoint folder (no training). The slow test trains ACT for
6 steps straight and 3 + resume + 3, on the synthetic dataset, and requires bit-identical
weights, training state and loss history. The full 40-step proof for ACT and Diffusion is
``policies/dev/check_resume.py``.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from policies import train as T
from tests.helpers import REPO_ROOT

DATASET = Path("data/lerobot/_synth_touch")


def _fake_checkpoint(run_dir: Path, steps: int, device: str = "cpu") -> None:
    pretrained = run_dir / T.PRETRAINED_SUBDIR
    pretrained.mkdir(parents=True)
    (pretrained / "train_config.json").write_text(json.dumps(
        {"steps": steps, "seed": 0, "batch_size": 64, "policy": {"device": device}}))
    (run_dir / "checkpoints" / "last" / T.TRACE_FILENAME).write_text(json.dumps(
        {"step": 2, "loss": [1.0, 0.5], "terms": [{}, {}], "n_resumes": 0, "sessions": []}))


def _main(monkeypatch, argv):
    import torch

    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "CUBLAS_WORKSPACE_CONFIG", "HF_HUB_OFFLINE"):
        monkeypatch.setenv(var, "x")
        monkeypatch.delenv(var)
    threads = torch.get_num_threads()
    try:
        return T.main(argv)
    finally:
        torch.set_num_threads(threads)


def _argv(steps: int) -> list[str]:
    return ["--policy", "act", "--obs", "touch", "--seed", "0", "--steps", str(steps), "--dataset_root",
            str(REPO_ROOT / DATASET), "--run_name", "_resume_guard", "--resume"]


def test_load_checkpoint_trace_requires_the_trace(tmp_path):
    with pytest.raises(FileNotFoundError):
        T.load_checkpoint_trace(tmp_path)


def test_resume_without_checkpoint_is_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(T, "SCRATCH_DIR", tmp_path)
    assert _main(monkeypatch, _argv(4)) == T.EXIT_USAGE


def test_resume_with_other_step_count_is_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(T, "SCRATCH_DIR", tmp_path)
    _fake_checkpoint(tmp_path / "_resume_guard", steps=4)
    assert _main(monkeypatch, _argv(8)) == T.EXIT_USAGE


def test_resume_of_a_cuda_run_on_cpu_is_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(T, "SCRATCH_DIR", tmp_path)
    _fake_checkpoint(tmp_path / "_resume_guard", steps=4, device="cuda")
    assert _main(monkeypatch, _argv(4)) == T.EXIT_USAGE


@pytest.mark.slow
def test_resume_is_bit_identical_act():
    from safetensors.torch import load_file
    import torch

    common = [sys.executable, "-m", "policies.train", "--policy", "act", "--obs", "touch", "--seed", "0", "--steps", "6",
              "--threads", "1", "--dataset_root", str(DATASET), "--save_every", "3", "--skip_val"]
    for extra, name in (([], "_test_resume_straight"), (["--stop_after", "3"], "_test_resume_split"),
                        (["--resume"], "_test_resume_split")):
        subprocess.run([*common, "--run_name", name, *extra], cwd=REPO_ROOT, check=True, capture_output=True)
    a, b = (REPO_ROOT / "runs/_scratch" / n for n in ("_test_resume_straight", "_test_resume_split"))
    last = Path("checkpoints/last")
    for rel in (T.PRETRAINED_SUBDIR / "model.safetensors", last / "training_state/optimizer_state.safetensors",
                last / "training_state/rng_state.safetensors"):
        ta, tb = load_file(str(a / rel)), load_file(str(b / rel))
        assert set(ta) == set(tb) and all(torch.equal(ta[k], tb[k]) for k in ta), rel
    ma, mb = (json.loads((d / T.METRICS_FILENAME).read_text()) for d in (a, b))
    assert ma["final_train_loss"] == mb["final_train_loss"]
    assert ma["config_hash"] == mb["config_hash"]
    assert (ma["n_resumes"], mb["n_resumes"]) == (0, 1)
