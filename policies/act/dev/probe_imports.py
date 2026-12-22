"""Development probe: which LeRobot pieces import in this environment."""

import importlib
import traceback

MODULES = [
    "datasets",
    "pyarrow",
    "pandas",
    "accelerate",
    "diffusers",
    "draccus",
    "safetensors",
    "einops",
    "torchvision",
    "lerobot.configs.train",
    "lerobot.policies.act.configuration_act",
    "lerobot.policies.act.modeling_act",
    "lerobot.policies.factory",
    "lerobot.processor",
    "lerobot.optim.factory",
    "lerobot.datasets",
    "lerobot.datasets.factory",
    "lerobot.scripts.lerobot_train",
]

for name in MODULES:
    try:
        mod = importlib.import_module(name)
        print(f"OK   {name} {getattr(mod, '__version__', '')}")
    except Exception as exc:  # noqa: BLE001
        last = traceback.format_exception_only(type(exc), exc)[-1].strip()
        print(f"FAIL {name}: {last[:300]}")
