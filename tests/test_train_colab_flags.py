"""docs/PROTOCOL.md §10.22 launcher flags (`--device`, `--save_every`, `--resume`, `--num_workers`).

No training runs here: the tests cover argument parsing, the LeRobot argument list, the resume
guard, the configuration hash and the determinism / version records.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from policies import train as T

DATASET = Path("data/lerobot/_synth_touch")
BASE = ["--policy", "act", "--obs", "touch", "--seed", "0", "--steps", "40"]


def _args(**kw):
    defaults = dict(policy_args=["--policy.type=act"], dataset_root=DATASET, train_episodes=[0, 1], run_dir=Path("runs/_scratch/_x"),
                    run_name="_x", steps=40, batch_size=64, seed=0)
    defaults.update(kw)
    return T.build_lerobot_args(**defaults)


def test_new_flags_default_to_unchanged_cpu_behaviour():
    a = T.parse_args(BASE)
    assert (a.device, a.save_every, a.resume, a.num_workers, a.fast_data) == ("cpu", 0, False, 0, False)
    assert T.parse_args([*BASE, "--fast_data"]).fast_data is True


@pytest.mark.parametrize("flag", ["--save_every", "--num_workers"])
def test_negative_counts_are_rejected(flag):
    with pytest.raises(SystemExit):
        T.parse_args([*BASE, flag, "-1"])


def test_device_choice_is_restricted():
    with pytest.raises(SystemExit):
        T.parse_args([*BASE, "--device", "tpu"])


def test_lerobot_args_cpu_default():
    args = _args()
    assert "--policy.device=cpu" in args
    assert "--save_freq=40" in args  # only the final checkpoint
    assert "--num_workers=0" in args
    assert not any(a.startswith("--cudnn_deterministic") or a.startswith("--tf32") for a in args)


def test_lerobot_args_cuda_save_every_and_workers():
    args = _args(device="cuda", save_every=10, num_workers=4)
    assert "--policy.device=cuda" in args
    assert "--save_freq=10" in args
    assert "--num_workers=4" in args
    assert "--cudnn_deterministic=true" in args and "--tf32=false" in args


def test_resume_mismatches():
    saved = {"steps": 40, "seed": 0, "batch_size": 64, "policy": {"device": "cuda"}}
    assert T.resume_mismatches(saved, steps=40, seed=0, batch_size=64, device="cuda") == []
    found = T.resume_mismatches(saved, steps=100, seed=0, batch_size=64, device="cpu")
    assert len(found) == 2 and any("steps" in f for f in found) and any("device" in f for f in found)


def test_config_hash_ignores_resume_fields_and_json_number_types():
    base = {"steps": 40, "seed": 0, "resume": False, "checkpoint_path": None, "output_dir": "a", "job_name": "a",
            "timeout_s": 1800, "policy": {"type": "act", "flag": False, "optimizer_lr": 1e-4}, "dataset": {"root": "x"}}
    resumed = json.loads(json.dumps(base))
    resumed.update(resume=True, checkpoint_path="a/checkpoints/last", output_dir="b", job_name="b", timeout_s=1800.0)
    resumed["policy"]["flag"] = 0  # LeRobot writes some booleans back as integers on resume
    assert T.config_hash(base) == T.config_hash(resumed)
    changed = json.loads(json.dumps(base))
    changed["policy"]["optimizer_lr"] = 2e-4
    assert T.config_hash(base) != T.config_hash(changed)


def test_environment_info_records_versions():
    info = T.environment_info("cpu")
    for key in ("device", "gpu_name", "torch_version", "cuda_version", "cudnn_version", "lerobot_version"):
        assert key in info
    assert info["device"] == "cpu" and info["gpu_name"] is None


def test_determinism_flags_are_recorded_and_read_back(monkeypatch):
    import torch

    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    saved = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
             torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark,
             torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    try:
        flags = T.configure_cuda_determinism()
        back = T.read_back_determinism()
    finally:
        torch.use_deterministic_algorithms(saved[0], warn_only=saved[1])
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = saved[2], saved[3]
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved[4], saved[5]
    for name in ("CUBLAS_WORKSPACE_CONFIG", "use_deterministic_algorithms", "cudnn.deterministic", "cudnn.benchmark",
                 "cuda.matmul.allow_tf32", "cudnn.allow_tf32"):
        assert name in flags and "ok" in flags[name]
    assert all(flags[n]["ok"] for n in flags if n != "CUBLAS_WORKSPACE_CONFIG")
    assert back["deterministic_algorithms_enabled"] is True
    assert back["cudnn.deterministic"] is True and back["cudnn.benchmark"] is False
    assert back["cuda.matmul.allow_tf32"] is False and back["cudnn.allow_tf32"] is False


def _isolated_main(monkeypatch, argv):
    """Run ``main`` without leaking its thread and environment settings into the test process."""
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


def test_cuda_request_without_cuda_exits_with_usage_error(monkeypatch):
    import torch

    if torch.cuda.is_available():
        pytest.skip("CUDA is available here")
    assert _isolated_main(monkeypatch, [*BASE, "--device", "cuda", "--dataset_root", str(DATASET)]) == T.EXIT_USAGE


def test_load_policy_maps_every_device_step_away_from_cuda(monkeypatch, tmp_path):
    """Regression: a GPU-trained checkpoint's postprocessor device step says cuda; loading on the
    CPU must override it (and the preprocessor's) so evaluation runs on a CPU-only machine."""
    import lerobot.configs.policies as cfg_mod
    import lerobot.policies.factory as factory

    seen = {}

    class _Cfg:
        type = "act"
        device = "cuda"

    class _Policy:
        def eval(self):
            return self

    class _Cls:
        @staticmethod
        def from_pretrained(path, config):
            seen["policy_device"] = config.device
            return _Policy()

    def fake_processors(config, pretrained_path=None, preprocessor_overrides=None, postprocessor_overrides=None, **kw):
        seen["pre"], seen["post"] = preprocessor_overrides, postprocessor_overrides
        return "pre", "post"

    monkeypatch.setattr(cfg_mod.PreTrainedConfig, "from_pretrained", classmethod(lambda cls, path: _Cfg()))
    monkeypatch.setattr(factory, "get_policy_class", lambda name: _Cls)
    monkeypatch.setattr(factory, "make_pre_post_processors", fake_processors)
    T.load_policy_and_processors(tmp_path, device="cpu")
    assert seen["policy_device"] == "cpu"
    assert seen["pre"] == {"device_processor": {"device": "cpu"}}
    assert seen["post"] == {"device_processor": {"device": "cpu"}}


def _smoke_checkpoint() -> Path | None:
    for run in ("_pe3_smoke20_act", "_smoke_act_touch", "_pe3_smoke20_diffusion", "_smoke_diffusion_notouch"):
        found = sorted((Path("runs/_scratch") / run / "checkpoints").glob("0*/pretrained_model"))
        if found:
            return found[-1]
    return None


def test_cuda_labelled_checkpoint_runs_on_cpu(tmp_path):
    """Every device field of a saved checkpoint rewritten to cuda; PolicyRunner on the CPU still acts."""
    import shutil

    import numpy as np

    from policies.infer import PolicyRunner

    src = _smoke_checkpoint()
    if src is None:
        pytest.skip("no scratch smoke checkpoint in runs/_scratch (run a 20-step policies.train smoke run)")
    dst = tmp_path / "pretrained_model"
    shutil.copytree(src, dst)
    for name in ("config.json", "policy_preprocessor.json", "policy_postprocessor.json"):
        text = (dst / name).read_text().replace('"device": "cpu"', '"device": "cuda"')
        (dst / name).write_text(text)
        assert '"device": "cuda"' in text
    obs_mode = "touch" if json.loads((dst / "config.json").read_text())["input_features"]["observation.environment_state"]["shape"][0] > 2 else "notouch"
    runner = PolicyRunner(str(dst), obs_mode, device="cpu")
    runner.reset(seed=0)
    obs = {"state": np.array([0.5, 0.0, 0.2, 0.02], np.float32), "hole_estimate": np.array([0.5, 0.0], np.float32),
           "touch_taxels": np.zeros(18, np.float32), "wrist_ft": np.zeros(6, np.float32)}
    for _ in range(3):
        action = runner.act(obs)
        assert np.all(np.isfinite(action)) and action.shape == (3,)
    assert {str(p.device) for p in runner.policy.parameters()} == {"cpu"}


def test_fast_data_resume_mismatch():
    """docs/PROTOCOL.md §10.27: a run uses the fast data path in every session or in none."""
    assert T.fast_data_resume_mismatch([{"fast_data": True}, {"fast_data": True}], True) is None
    assert T.fast_data_resume_mismatch([{"fast_data": False}], False) is None
    assert "fast_data=True" in T.fast_data_resume_mismatch([{"fast_data": True}], False)
    assert "fast_data=False" in T.fast_data_resume_mismatch([{"fast_data": False}], True)
    assert T.fast_data_resume_mismatch([{"device": "cpu"}], False) is not None   # not recorded: refused
    assert T.fast_data_resume_mismatch([], True) is not None


def _fake_checkpoint(run_name: str, sessions: list[dict]) -> Path:
    run_dir = T.resolve_run_dir(run_name)
    pretrained = run_dir / T.PRETRAINED_SUBDIR
    pretrained.mkdir(parents=True)
    (pretrained / "train_config.json").write_text(json.dumps(
        {"steps": 40, "seed": 0, "batch_size": 64, "policy": {"device": "cpu"}}))
    (run_dir / "checkpoints" / "last" / T.TRACE_FILENAME).write_text(json.dumps(
        {"step": 4, "loss": [1.0] * 4, "terms": [{}] * 4, "n_resumes": 0, "sessions": sessions}))
    return run_dir


@pytest.mark.parametrize("saved_fast,resume_flags", [(True, []), (False, ["--fast_data"])])
def test_resume_refuses_a_different_fast_data_setting(monkeypatch, capsys, saved_fast, resume_flags):
    import shutil
    import uuid

    if not (DATASET / "meta" / "info.json").is_file():
        pytest.skip(f"{DATASET} not built")
    name = f"_test_fd_resume_{uuid.uuid4().hex[:8]}"
    run_dir = _fake_checkpoint(name, [{"resumed": False, "device": "cpu", "fast_data": saved_fast, "steps_done": 4}])
    try:
        rc = _isolated_main(monkeypatch, [*BASE, "--dataset_root", str(DATASET), "--run_name", name, "--resume",
                                          *resume_flags])
        assert rc == T.EXIT_USAGE
        assert "fast_data" in capsys.readouterr().err
        assert not (run_dir / "train_metrics.json").exists()
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
