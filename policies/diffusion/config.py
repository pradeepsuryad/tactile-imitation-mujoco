"""Diffusion Policy configuration for the insertion task (state-only, no images).

Values follow docs/PROTOCOL.md §6. The same list is used for the touch and the no-touch
dataset: only the input dimension of ``observation.environment_state`` differs, and that
is read from the dataset by LeRobot, not set here.

State-only operation in LeRobot's ``DiffusionConfig``: the policy needs
``observation.state`` plus either images or ``observation.environment_state``. With no
image feature in the dataset, no vision backbone is built and the crop / resize /
backbone options are never read, so they are left at their defaults. The conditioning
vector is ``n_obs_steps * (state_dim + environment_state_dim)``.
"""

from __future__ import annotations

import hashlib
import json

POLICY_TYPE = "diffusion"

# docs/PROTOCOL.md §6 starting configuration.
N_OBS_STEPS = 2
HORIZON = 16
N_ACTION_STEPS = 8
# U-Net widths set by docs/PROTOCOL.md §10.21 from the throughput benchmark (identical for every
# diffusion run). N_GROUPS (8) divides every width, as GroupNorm requires.
DOWN_DIMS = (32, 64, 128)
CONTRACT_DOWN_DIMS = (64, 128, 256)  # docs/PROTOCOL.md §6 starting value, for reference
NOISE_SCHEDULER_TYPE = "DDIM"
NUM_TRAIN_TIMESTEPS = 100
# Deviation from the docs/PROTOCOL.md §6 starting value of 10. The project rule is that one
# action chunk must be generated in under 50 ms on one CPU thread, otherwise 8 DDIM steps
# are used for every diffusion run. Measured on the development machine (1 thread, step
# counts interleaved in one process): 10 steps took more than 50 ms at the median, 8 steps
# less. The measurement script is policies/diffusion/dev/bench_infer.py --interleave.
# This is an inference-only setting: training uses NUM_TRAIN_TIMESTEPS and is unaffected.
NUM_INFERENCE_STEPS = 8
CONTRACT_NUM_INFERENCE_STEPS = 10
LEARNING_RATE = 1e-4
BATCH_SIZE = 64

# Not listed in docs/PROTOCOL.md §6: pinned to the LeRobot 0.7.0 defaults so that a change of
# library defaults cannot silently change the model.
KERNEL_SIZE = 5
N_GROUPS = 8
if any(width % N_GROUPS for width in DOWN_DIMS):
    raise ValueError(f"GroupNorm needs every U-Net width {DOWN_DIMS} to be divisible by n_groups={N_GROUPS}")
DIFFUSION_STEP_EMBED_DIM = 128
USE_FILM_SCALE_MODULATION = True
BETA_SCHEDULE = "squaredcos_cap_v2"
BETA_START = 1e-4
BETA_END = 0.02
PREDICTION_TYPE = "epsilon"
CLIP_SAMPLE = True
CLIP_SAMPLE_RANGE = 1.0
OPTIMIZER_BETAS = (0.95, 0.999)
OPTIMIZER_EPS = 1e-8
OPTIMIZER_WEIGHT_DECAY = 1e-6
LR_SCHEDULER = "cosine"
LR_WARMUP_STEPS = 500
GRAD_CLIP_NORM = 10.0  # LeRobot AdamConfig default
# horizon - n_action_steps - n_obs_steps + 1: frames at the end of an episode that are
# not used as sample starts, so that action chunks are not mostly padding.
DROP_N_LAST_FRAMES = HORIZON - N_ACTION_STEPS - N_OBS_STEPS + 1

# Normalisation. LeRobot types ``observation.environment_state`` as ENV, and the default
# mapping of DiffusionConfig has no ENV entry, which leaves that vector (hole estimate,
# taxel forces, wrist force/torque) unnormalised. ENV is therefore set explicitly, to
# mean/std (docs/PROTOCOL.md §10.17): the touch channels are heavy-tailed (contact transients
# reach the sensor saturation limit), and under min/max scaling a single transient would
# set the scale of a whole channel. The same mapping is used for touch and no-touch.
# ``clip_sample`` assumes actions scaled to [-1, 1], hence MIN_MAX for ACTION; STATE keeps
# MIN_MAX as well.
NORMALIZATION_MAPPING = {
    "VISUAL": "MEAN_STD",
    "STATE": "MIN_MAX",
    "ENV": "MEAN_STD",
    "ACTION": "MIN_MAX",
}


def _bool(value: bool) -> str:
    return "true" if value else "false"


def policy_cli_args() -> list[str]:
    """Return the LeRobot ``--policy.*`` overrides for Diffusion Policy (docs/PROTOCOL.md §10.6).

    The list is identical for every diffusion run in the grid.
    """
    down_dims = "[" + ",".join(str(d) for d in DOWN_DIMS) + "]"
    betas = "[" + ",".join(str(b) for b in OPTIMIZER_BETAS) + "]"
    return [
        f"--policy.type={POLICY_TYPE}",
        f"--policy.n_obs_steps={N_OBS_STEPS}",
        f"--policy.horizon={HORIZON}",
        f"--policy.n_action_steps={N_ACTION_STEPS}",
        f"--policy.drop_n_last_frames={DROP_N_LAST_FRAMES}",
        f"--policy.down_dims={down_dims}",
        f"--policy.kernel_size={KERNEL_SIZE}",
        f"--policy.n_groups={N_GROUPS}",
        f"--policy.diffusion_step_embed_dim={DIFFUSION_STEP_EMBED_DIM}",
        f"--policy.use_film_scale_modulation={_bool(USE_FILM_SCALE_MODULATION)}",
        f"--policy.noise_scheduler_type={NOISE_SCHEDULER_TYPE}",
        f"--policy.num_train_timesteps={NUM_TRAIN_TIMESTEPS}",
        f"--policy.num_inference_steps={NUM_INFERENCE_STEPS}",
        f"--policy.beta_schedule={BETA_SCHEDULE}",
        f"--policy.beta_start={BETA_START}",
        f"--policy.beta_end={BETA_END}",
        f"--policy.prediction_type={PREDICTION_TYPE}",
        f"--policy.clip_sample={_bool(CLIP_SAMPLE)}",
        f"--policy.clip_sample_range={CLIP_SAMPLE_RANGE}",
        f"--policy.optimizer_lr={LEARNING_RATE}",
        f"--policy.optimizer_betas={betas}",
        f"--policy.optimizer_eps={OPTIMIZER_EPS}",
        f"--policy.optimizer_weight_decay={OPTIMIZER_WEIGHT_DECAY}",
        f"--policy.scheduler_name={LR_SCHEDULER}",
        f"--policy.scheduler_warmup_steps={LR_WARMUP_STEPS}",
        "--policy.normalization_mapping=" + json.dumps(NORMALIZATION_MAPPING, separators=(",", ":")),
    ]


def config_dict() -> dict:
    """Every setting that defines a diffusion run, as plain JSON-serialisable values."""
    return {
        "policy": POLICY_TYPE,
        "n_obs_steps": N_OBS_STEPS,
        "horizon": HORIZON,
        "n_action_steps": N_ACTION_STEPS,
        "drop_n_last_frames": DROP_N_LAST_FRAMES,
        "down_dims": list(DOWN_DIMS),
        "kernel_size": KERNEL_SIZE,
        "n_groups": N_GROUPS,
        "diffusion_step_embed_dim": DIFFUSION_STEP_EMBED_DIM,
        "use_film_scale_modulation": USE_FILM_SCALE_MODULATION,
        "noise_scheduler_type": NOISE_SCHEDULER_TYPE,
        "num_train_timesteps": NUM_TRAIN_TIMESTEPS,
        "num_inference_steps": NUM_INFERENCE_STEPS,
        "beta_schedule": BETA_SCHEDULE,
        "beta_start": BETA_START,
        "beta_end": BETA_END,
        "prediction_type": PREDICTION_TYPE,
        "clip_sample": CLIP_SAMPLE,
        "clip_sample_range": CLIP_SAMPLE_RANGE,
        "optimizer_lr": LEARNING_RATE,
        "optimizer_betas": list(OPTIMIZER_BETAS),
        "optimizer_eps": OPTIMIZER_EPS,
        "optimizer_weight_decay": OPTIMIZER_WEIGHT_DECAY,
        "scheduler_name": LR_SCHEDULER,
        "scheduler_warmup_steps": LR_WARMUP_STEPS,
        "grad_clip_norm": GRAD_CLIP_NORM,
        "batch_size": BATCH_SIZE,
        "normalization_mapping": dict(NORMALIZATION_MAPPING),
    }


def config_hash() -> str:
    """Short SHA-256 of :func:`config_dict`; equal hashes mean equal run configurations."""
    blob = json.dumps(config_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


if __name__ == "__main__":
    print("\n".join(policy_cli_args()))
    print("config_hash", config_hash())
