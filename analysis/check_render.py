"""Check that offscreen rendering and MP4/GIF writing work on this machine.

    python -m analysis.check_render [out_dir]

Writes a PNG, a short MP4 and a GIF of random-action frames to a scratch folder (default
runs/_scratch/render_check/) and prints what worked. Exit code 0 = rendered frames available,
1 = no frames (the report then uses the matplotlib trace animation instead).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

from analysis import video
from analysis.load import REPO_ROOT


def main(out_dir: str | None = None) -> int:
    out = Path(out_dir) if out_dir else REPO_ROOT / "runs" / "_scratch" / "render_check"
    out.mkdir(parents=True, exist_ok=True)
    print(f"MUJOCO_GL={os.environ.get('MUJOCO_GL')}")
    from sim.env import TactileInsertionEnv
    t0 = time.time()
    env = TactileInsertionEnv(seed=10_000, noise_sigma_mm=2.0, render=True)
    env.reset()
    frames = []
    for i in range(20):
        env.step(np.array([0.0, 0.0, -0.002], dtype=np.float32))
        f = env.render_frame()
        if f is None:
            print("render_frame() returned None: no GL backend")
            return 1
        frames.append(np.asarray(f))
    f = frames[-1]
    print(f"frames: {len(frames)} shape={f.shape} dtype={f.dtype} min={f.min()} max={f.max()} mean={f.mean():.1f} "
          f"render_s_per_frame={(time.time() - t0) / len(frames):.3f}")
    if f.max() == f.min():
        print("frames are a single flat colour: treat rendering as unavailable")
        return 1
    from PIL import Image
    Image.fromarray(f[..., :3].astype(np.uint8)).save(out / "frame.png")
    stats = video.write_video([("render check", "random downward motion, not a result", frames)],
                              out / "check.mp4", out / "check.gif", fps=10)
    print(f"video: {stats}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
