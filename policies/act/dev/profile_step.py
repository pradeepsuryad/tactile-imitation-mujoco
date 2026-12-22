"""Development probe: where does one ACT optimiser step spend its time on this CPU?

Builds the contract's ACT model directly, feeds random batches, and times forward,
backward and the optimiser step for a few thread counts. Prints the machine load so the
numbers can be read in context (the machine is shared during development).
"""

from __future__ import annotations

import os
import sys
import time

import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy

from policies.act import config as act_config


def build(env_dim: int) -> ACTPolicy:
    cfg = ACTConfig(
        dim_model=act_config.DIM_MODEL,
        n_heads=act_config.N_HEADS,
        dim_feedforward=act_config.DIM_FEEDFORWARD,
        n_encoder_layers=act_config.N_ENCODER_LAYERS,
        n_decoder_layers=act_config.N_DECODER_LAYERS,
        n_vae_encoder_layers=act_config.N_VAE_ENCODER_LAYERS,
        chunk_size=act_config.CHUNK_SIZE,
        n_action_steps=act_config.N_ACTION_STEPS,
        use_vae=act_config.USE_VAE,
        kl_weight=act_config.KL_WEIGHT,
        device="cpu",
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(4,)),
            "observation.environment_state": PolicyFeature(type=FeatureType.ENV, shape=(env_dim,)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(3,))},
    )
    return ACTPolicy(cfg)


def main() -> None:
    batch_size = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    n_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    print("loadavg", open("/proc/loadavg").read().strip(), "cpus", os.cpu_count())
    print("torch", torch.__version__, "mkldnn", torch.backends.mkldnn.is_available())
    policy = build(26)
    policy.train()
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-4, weight_decay=1e-4)
    batch = {
        "observation.state": torch.randn(batch_size, 4),
        "observation.environment_state": torch.randn(batch_size, 26),
        "action": torch.randn(batch_size, act_config.CHUNK_SIZE, 3),
        "action_is_pad": torch.zeros(batch_size, act_config.CHUNK_SIZE, dtype=torch.bool),
    }
    for threads in (1, 2):
        torch.set_num_threads(threads)
        fwd = bwd = stp = 0.0
        for i in range(n_steps + 3):
            t0 = time.perf_counter()
            loss, _ = policy(batch)
            t1 = time.perf_counter()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
            t2 = time.perf_counter()
            opt.step()
            opt.zero_grad()
            t3 = time.perf_counter()
            if i >= 3:
                fwd += t1 - t0
                bwd += t2 - t1
                stp += t3 - t2
        total = fwd + bwd + stp
        print(
            f"threads={threads} batch={batch_size} per-step: forward {fwd / n_steps * 1e3:.1f} ms, "
            f"backward {bwd / n_steps * 1e3:.1f} ms, optimiser {stp / n_steps * 1e3:.1f} ms, "
            f"total {total / n_steps * 1e3:.1f} ms = {n_steps / total:.2f} steps/s"
        )
    print("loadavg", open("/proc/loadavg").read().strip())


if __name__ == "__main__":
    main()
