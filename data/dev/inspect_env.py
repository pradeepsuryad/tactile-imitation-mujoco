"""Report which optional packages the LeRobot dataset stack needs and which are installed."""
from __future__ import annotations

import importlib
import importlib.metadata as md
import pathlib
import traceback

import lerobot

for pkg in ("datasets", "pyarrow", "pandas", "huggingface_hub", "av", "torchcodec", "jsonlines",
            "safetensors", "draccus", "einops", "diffusers", "packaging", "tqdm", "fsspec"):
    try:
        print(f"{pkg:18s} {md.version(pkg)}")
    except md.PackageNotFoundError:
        print(f"{pkg:18s} MISSING")

root = pathlib.Path(lerobot.__file__).parent
print("root", root)
for p in sorted(root.iterdir()):
    print("  ", p.name)
ds = root / "datasets"
if ds.exists():
    for p in sorted(ds.iterdir()):
        print("   datasets/", p.name, p.stat().st_size if p.is_file() else "")

print("requires:")
for r in md.requires("lerobot") or []:
    print("   ", r)

for name in ("lerobot.datasets", "lerobot.datasets.lerobot_dataset", "lerobot.datasets.utils",
             "lerobot.datasets.compute_stats", "lerobot.policies.act.modeling_act",
             "lerobot.policies.diffusion.modeling_diffusion", "lerobot.scripts.lerobot_train",
             "lerobot.scripts.train"):
    try:
        importlib.import_module(name)
        print("OK  ", name)
    except Exception:  # noqa: BLE001
        print("FAIL", name, "::", traceback.format_exc().strip().splitlines()[-1][:300])
