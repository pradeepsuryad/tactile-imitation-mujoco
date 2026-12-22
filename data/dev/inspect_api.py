"""Print the installed LeRobot dataset API (import path, signatures) for reference."""
from __future__ import annotations

import importlib
import inspect

import lerobot

print("lerobot", lerobot.__version__, lerobot.__file__)
mod = None
for name in ("lerobot.datasets.lerobot_dataset", "lerobot.common.datasets.lerobot_dataset"):
    try:
        mod = importlib.import_module(name)
        print("import path:", name, "->", mod.__file__)
        break
    except Exception as exc:  # noqa: BLE001
        print("no", name, repr(exc)[:200])
if mod is not None:
    cls = mod.LeRobotDataset
    for meth in ("__init__", "create", "add_frame", "save_episode", "finalize", "consolidate"):
        fn = getattr(cls, meth, None)
        if fn is None:
            print(meth, ": absent")
        else:
            print(meth, inspect.signature(fn))
    print("CODEBASE_VERSION", getattr(mod, "CODEBASE_VERSION", None))
