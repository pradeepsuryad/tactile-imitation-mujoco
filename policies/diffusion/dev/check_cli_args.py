"""Parse policy_cli_args() with the same draccus machinery the LeRobot trainer uses.

Run from the repo root: python policies/diffusion/dev/check_cli_args.py
It needs neither a dataset nor the `diffusers` package: it checks only that every flag is
accepted and lands on the intended DiffusionConfig field.
"""
from __future__ import annotations

import sys

import draccus
import lerobot.policies  # noqa: F401  (registers the policy config choices, as the trainer does)
from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature

from policies.diffusion import config as dp


def main() -> int:
    args = [
        "--dataset.repo_id=local/_synth_touch",
        "--policy.device=cpu",
        "--policy.push_to_hub=false",
        *dp.policy_cli_args(),
    ]
    cfg = draccus.parse(config_class=TrainPipelineConfig, args=args)
    pol = cfg.policy
    print("parsed policy type:", pol.type, type(pol).__name__)

    expected = {
        "n_obs_steps": dp.N_OBS_STEPS,
        "horizon": dp.HORIZON,
        "n_action_steps": dp.N_ACTION_STEPS,
        "drop_n_last_frames": dp.DROP_N_LAST_FRAMES,
        "down_dims": tuple(dp.DOWN_DIMS),
        "kernel_size": dp.KERNEL_SIZE,
        "n_groups": dp.N_GROUPS,
        "diffusion_step_embed_dim": dp.DIFFUSION_STEP_EMBED_DIM,
        "use_film_scale_modulation": dp.USE_FILM_SCALE_MODULATION,
        "noise_scheduler_type": dp.NOISE_SCHEDULER_TYPE,
        "num_train_timesteps": dp.NUM_TRAIN_TIMESTEPS,
        "num_inference_steps": dp.NUM_INFERENCE_STEPS,
        "beta_schedule": dp.BETA_SCHEDULE,
        "beta_start": dp.BETA_START,
        "beta_end": dp.BETA_END,
        "prediction_type": dp.PREDICTION_TYPE,
        "clip_sample": dp.CLIP_SAMPLE,
        "clip_sample_range": dp.CLIP_SAMPLE_RANGE,
        "optimizer_lr": dp.LEARNING_RATE,
        "optimizer_betas": tuple(dp.OPTIMIZER_BETAS),
        "optimizer_eps": dp.OPTIMIZER_EPS,
        "optimizer_weight_decay": dp.OPTIMIZER_WEIGHT_DECAY,
        "scheduler_name": dp.LR_SCHEDULER,
        "scheduler_warmup_steps": dp.LR_WARMUP_STEPS,
    }
    bad = 0
    for key, want in expected.items():
        got = getattr(pol, key)
        got_cmp = tuple(got) if isinstance(got, (list, tuple)) else got
        ok = got_cmp == want
        bad += not ok
        print(f"  {'ok ' if ok else 'BAD'} {key} = {got!r}")

    norm = {str(k): v for k, v in pol.normalization_mapping.items()}
    print("  normalization_mapping:", norm)
    for key, want in dp.NORMALIZATION_MAPPING.items():
        got = pol.normalization_mapping.get(key)
        ok = got == NormalizationMode(want)
        bad += not ok
        print(f"  {'ok ' if ok else 'BAD'} norm[{key}] = {got!r}")

    opt = pol.get_optimizer_preset()
    print("  optimizer preset:", opt)
    print("  grad_clip_norm ok:", opt.grad_clip_norm == dp.GRAD_CLIP_NORM)
    bad += opt.grad_clip_norm != dp.GRAD_CLIP_NORM
    print("  lr scheduler preset:", pol.get_scheduler_preset())

    # State-only feature validation for both observation modes.
    for env_dim in (26, 2):
        pol.input_features = {
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(4,)),
            "observation.environment_state": PolicyFeature(type=FeatureType.ENV, shape=(env_dim,)),
        }
        pol.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(3,))}
        pol.validate_features()
        print(f"  ok  validate_features without images, env_dim={env_dim}")

    print("config_hash", dp.config_hash())
    print("RESULT", "PASS" if bad == 0 else f"FAIL ({bad})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
