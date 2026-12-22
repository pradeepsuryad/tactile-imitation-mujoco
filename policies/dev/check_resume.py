"""Development check: exact resume, device mapping and the saved environment-state normalisation.

usage: python policies/dev/check_resume.py OUT_JSON POLICY=STRAIGHT_RUN_DIR,SPLIT_RUN_DIR [...]

For each policy, STRAIGHT ran 40 steps with a checkpoint every 20; SPLIT ran the same command
stopped after 20 steps, then ``--resume`` for the remaining 20. The final weights, optimizer
state, LR-scheduler state, RNG state and the whole per-step loss history must be bit-identical.
Also checked: a checkpoint whose files say ``cuda`` loads on the CPU through ``PolicyRunner``,
and the Diffusion preprocessor saved in the checkpoint normalises ``observation.environment_state``
with mean/std (docs/PROTOCOL.md §10.17).
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

PRETRAINED = Path("checkpoints") / "last" / "pretrained_model"
TRAINING_STATE = Path("checkpoints") / "last" / "training_state"


def _tensors_equal(a: Path, b: Path) -> tuple[bool, list[str]]:
    import torch
    from safetensors.torch import load_file

    ta, tb = load_file(str(a)), load_file(str(b))
    differ = sorted(k for k in set(ta) | set(tb) if k not in ta or k not in tb or not torch.equal(ta[k], tb[k]))
    return not differ, differ[:10]


def compare(straight: Path, split: Path) -> dict:
    out: dict = {"straight": straight.as_posix(), "split": split.as_posix()}
    ok, differ = _tensors_equal(straight / PRETRAINED / "model.safetensors", split / PRETRAINED / "model.safetensors")
    out["weights_bit_identical"], out["weights_differ"] = ok, differ
    for name in sorted(p.name for p in (straight / TRAINING_STATE).iterdir()):
        a, b = straight / TRAINING_STATE / name, split / TRAINING_STATE / name
        if name.endswith(".safetensors"):
            same, _ = _tensors_equal(a, b)
        else:
            same = a.read_bytes() == b.read_bytes()
        out[f"training_state/{name}_identical"] = same
    ma = json.loads((straight / "train_metrics.json").read_text())
    mb = json.loads((split / "train_metrics.json").read_text())
    ta = json.loads((straight / "checkpoints" / "last" / "train_trace.json").read_text())
    tb = json.loads((split / "checkpoints" / "last" / "train_trace.json").read_text())
    out["loss_history_bit_identical"] = ta["loss"] == tb["loss"] and len(ta["loss"]) == 40
    out["first_differing_step"] = next((i + 1 for i, (x, y) in enumerate(zip(ta["loss"], tb["loss"])) if x != y), None)
    for key in ("final_train_loss", "last_step_train_loss", "config_hash", "n_resumes", "steps"):
        out[f"straight.{key}"], out[f"split.{key}"] = ma.get(key), mb.get(key)
    out["final_train_loss_bit_identical"] = ma["final_train_loss"] == mb["final_train_loss"]
    out["last_step_loss_bit_identical"] = ma["last_step_train_loss"] == mb["last_step_train_loss"]
    out["config_hash_equal"] = ma["config_hash"] == mb["config_hash"]
    out["split_recorded_one_resume"] = mb.get("n_resumes") == 1 and ma.get("n_resumes") == 0
    out["sessions_split"] = mb.get("sessions")
    return out


def gpu_checkpoint_on_cpu(run: Path, obs_mode: str, scratch: Path) -> dict:
    """Rewrite a checkpoint's device fields to ``cuda`` and load it on the CPU."""
    from policies.infer import PolicyRunner

    copy = scratch / f"cuda_labelled_{run.name}"
    shutil.rmtree(copy, ignore_errors=True)
    shutil.copytree(run / PRETRAINED, copy)
    cfg = json.loads((copy / "config.json").read_text())
    cfg["device"] = "cuda"
    (copy / "config.json").write_text(json.dumps(cfg, indent=2))
    pre = json.loads((copy / "policy_preprocessor.json").read_text())
    for step in pre["steps"]:
        if step.get("registry_name") == "device_processor":
            step["config"]["device"] = "cuda"
    (copy / "policy_preprocessor.json").write_text(json.dumps(pre, indent=2))
    runner = PolicyRunner(str(copy), obs_mode, device="cpu")
    obs = {"state": np.array([0.5, 0.0, 0.2, 0.02], np.float32), "hole_estimate": np.array([0.5, 0.0], np.float32),
           "touch_taxels": np.zeros(18, np.float32), "wrist_ft": np.zeros(6, np.float32)}
    runner.reset(seed=0)
    action = runner.act(obs)
    devices = sorted({str(p.device) for p in runner.policy.parameters()})
    return {"copy": copy.as_posix(), "parameter_devices": devices, "action": action.tolist(),
            "ok": devices == ["cpu"] and bool(np.all(np.isfinite(action)))}


def env_normalisation(run: Path) -> dict:
    """norm_map in the saved preprocessor, and a numerical check through the loaded preprocessor."""
    import torch
    from safetensors.torch import load_file

    from policies.train import load_policy_and_processors

    pre = json.loads((run / PRETRAINED / "policy_preprocessor.json").read_text())
    norm_map = next(s["config"]["norm_map"] for s in pre["steps"] if s.get("registry_name") == "normalizer_processor")
    stats = {}
    for path in (run / PRETRAINED).glob("*preprocessor*normalizer*.safetensors"):
        stats.update(load_file(str(path)))
    key = "observation.environment_state"
    mean, std = stats[f"{key}.mean"].double(), stats[f"{key}.std"].double()
    lo, hi = stats[f"{key}.min"].double(), stats[f"{key}.max"].double()
    _, preprocessor, _ = load_policy_and_processors(run / PRETRAINED, device="cpu")
    x = (mean + 0.5 * std).float()
    batch = {"observation.state": torch.zeros(4), key: x}
    with torch.inference_mode():
        z = preprocessor(batch)[key].reshape(-1).double()
    z_mean_std = (x.double() - mean) / (std + 1e-8)
    z_min_max = 2 * (x.double() - lo) / (hi - lo).clamp_min(1e-8) - 1
    return {
        "run": run.as_posix(), "norm_map": norm_map,
        "max_abs_diff_to_mean_std": float((z - z_mean_std).abs().max()),
        "max_abs_diff_to_min_max": float((z - z_min_max).abs().max()),
        "ok": norm_map.get("ENV") == "MEAN_STD" and float((z - z_mean_std).abs().max()) < 1e-5,
    }


def main(argv: list[str]) -> int:
    out_path = Path(argv[0])
    result: dict = {"policies": {}}
    for spec in argv[1:]:
        policy, runs = spec.split("=", 1)
        straight, split = (Path(p) for p in runs.split(","))
        entry = compare(straight, split)
        entry["gpu_labelled_checkpoint_loads_on_cpu"] = gpu_checkpoint_on_cpu(straight, "touch", out_path.parent)
        if policy == "diffusion":
            entry["env_normalisation"] = env_normalisation(straight)
        result["policies"][policy] = entry
    checks = {}
    for policy, e in result["policies"].items():
        checks[f"{policy}.weights_bit_identical"] = e["weights_bit_identical"]
        checks[f"{policy}.training_state_identical"] = all(v for k, v in e.items() if k.startswith("training_state/"))
        checks[f"{policy}.loss_history_bit_identical"] = e["loss_history_bit_identical"]
        checks[f"{policy}.final_train_loss_bit_identical"] = e["final_train_loss_bit_identical"]
        checks[f"{policy}.config_hash_equal"] = e["config_hash_equal"]
        checks[f"{policy}.one_resume_recorded"] = e["split_recorded_one_resume"]
        checks[f"{policy}.gpu_labelled_checkpoint_loads_on_cpu"] = e["gpu_labelled_checkpoint_loads_on_cpu"]["ok"]
        if "env_normalisation" in e:
            checks[f"{policy}.env_mean_std_in_saved_preprocessor"] = e["env_normalisation"]["ok"]
    result["checks"] = checks
    result["all_pass"] = all(checks.values())
    out_path.write_text(json.dumps(result, indent=2))
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'} {name}")
    print("RESULT", "PASS" if result["all_pass"] else "FAIL")
    return 0 if result["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
