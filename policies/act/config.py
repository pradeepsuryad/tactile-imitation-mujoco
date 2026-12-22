"""ACT (Action Chunking Transformer) configuration for the insertion task.

Values follow docs/PROTOCOL.md §6. The same list is used for the touch and the no-touch
dataset: only the input dimension of ``observation.environment_state`` differs, and that
is read from the dataset by LeRobot, not set here.
"""

from __future__ import annotations

import json

POLICY_TYPE = "act"

# docs/PROTOCOL.md §6 starting configuration, with the model width set by docs/PROTOCOL.md §10.21
# from the throughput benchmark (identical for every ACT run, touch and no-touch alike).
DIM_MODEL = 128
N_HEADS = 4
DIM_FEEDFORWARD = 512
# The docs/PROTOCOL.md §6 starting values, kept for reference and for the size benchmark.
CONTRACT_DIM_MODEL = 256
CONTRACT_N_HEADS = 8
CONTRACT_DIM_FEEDFORWARD = 1024
N_ENCODER_LAYERS = 2
N_DECODER_LAYERS = 1
# docs/PROTOCOL.md §6 gives "encoder layers 2" and does not list the VAE encoder separately.
# It is set to the same depth as the main encoder (the LeRobot default is 4).
N_VAE_ENCODER_LAYERS = 2
CHUNK_SIZE = 20
N_ACTION_STEPS = 10
USE_VAE = True
KL_WEIGHT = 10.0
LEARNING_RATE = 1e-4
BATCH_SIZE = 64
# LeRobot types `observation.environment_state` as an ENV feature, and ACT's default
# normalisation mapping has no ENV entry, which would pass the hole estimate, taxel forces
# and wrist force/torque to the network unscaled. ENV is therefore normalised the same way
# as the robot state (zero mean, unit variance, statistics from the training dataset).
NORMALIZATION_MAPPING = {
    "VISUAL": "MEAN_STD",
    "STATE": "MEAN_STD",
    "ENV": "MEAN_STD",
    "ACTION": "MEAN_STD",
}


def policy_cli_args() -> list[str]:
    """Return the LeRobot ``--policy.*`` overrides for ACT (docs/PROTOCOL.md §10.6).

    The list is identical for every ACT run in the grid. Temporal ensembling stays off
    (LeRobot default), so the policy executes ``N_ACTION_STEPS`` actions of each
    predicted chunk before it re-plans.
    """
    return [
        f"--policy.type={POLICY_TYPE}",
        f"--policy.dim_model={DIM_MODEL}",
        f"--policy.n_heads={N_HEADS}",
        f"--policy.dim_feedforward={DIM_FEEDFORWARD}",
        f"--policy.n_encoder_layers={N_ENCODER_LAYERS}",
        f"--policy.n_decoder_layers={N_DECODER_LAYERS}",
        f"--policy.n_vae_encoder_layers={N_VAE_ENCODER_LAYERS}",
        f"--policy.chunk_size={CHUNK_SIZE}",
        f"--policy.n_action_steps={N_ACTION_STEPS}",
        f"--policy.use_vae={'true' if USE_VAE else 'false'}",
        f"--policy.kl_weight={KL_WEIGHT}",
        f"--policy.optimizer_lr={LEARNING_RATE}",
        "--policy.normalization_mapping=" + json.dumps(NORMALIZATION_MAPPING, separators=(",", ":")),
    ]
