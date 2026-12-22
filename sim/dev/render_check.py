"""Render one frame (if a GL backend is available) and export the scene MJCF."""
from __future__ import annotations

import os

import numpy as np

from sim.env import TactileInsertionEnv
from sim.scene import export_xml

if __name__ == "__main__":
    print("exported", export_xml())
    env = TactileInsertionEnv(seed=0, render=True)
    env.reset(seed=0)
    frame = env.render_frame()
    if frame is None:
        print("render_frame() returned None (no GL backend)")
    else:
        print("frame", frame.shape, frame.dtype, "mean", float(frame.mean()))
        import imageio.v2 as imageio
        os.makedirs("logs", exist_ok=True)
        imageio.imwrite("logs/sim_render_check.png", frame)
        print("wrote logs/sim_render_check.png")
    off = TactileInsertionEnv(seed=0, render=False)
    off.reset(seed=0)
    print("render disabled ->", off.render_frame())
    env.close()
