"""Check which parts of the installed LeRobot stack import and construct for state-only diffusion."""
from __future__ import annotations

import importlib
import traceback


def try_import(name: str) -> None:
    try:
        importlib.import_module(name)
        print(f"IMPORT OK   {name}")
    except Exception as exc:  # noqa: BLE001
        last = traceback.format_exc().strip().splitlines()[-1]
        print(f"IMPORT FAIL {name}: {type(exc).__name__}: {last}")


for mod in (
    "lerobot.configs.train",
    "lerobot.scripts.lerobot_train",
    "lerobot.datasets",
    "lerobot.policies.factory",
    "lerobot.policies.diffusion.configuration_diffusion",
    "lerobot.policies.diffusion.modeling_diffusion",
    "lerobot.policies.act.modeling_act",
    "lerobot.optim.schedulers",
):
    try_import(mod)

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig  # noqa: E402

cfg = DiffusionConfig(
    n_obs_steps=2,
    horizon=16,
    n_action_steps=8,
    down_dims=(64, 128, 256),
    noise_scheduler_type="DDIM",
    num_train_timesteps=100,
    num_inference_steps=10,
    input_features={
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(4,)),
        "observation.environment_state": PolicyFeature(type=FeatureType.ENV, shape=(26,)),
    },
    output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(3,))},
    device="cpu",
)
cfg.validate_features()
print("CONFIG OK: state-only DiffusionConfig validates without images")
print("  image_features:", cfg.image_features, "| env_state:", cfg.env_state_feature)
print("  obs delta:", cfg.observation_delta_indices, "| action delta:", cfg.action_delta_indices)
print("  normalization:", cfg.normalization_mapping)

try:
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

    pol = DiffusionPolicy(cfg)
    print("POLICY OK params:", sum(p.numel() for p in pol.parameters()))
except Exception as exc:  # noqa: BLE001
    print(f"POLICY FAIL {type(exc).__name__}: {exc}")
