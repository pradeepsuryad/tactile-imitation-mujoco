"""Press the peg on the fixture rim at a given descent rate and log the grasp state."""
from __future__ import annotations

import sys

import numpy as np

from sim import env as E


def run(dz_mm: float, offset_mm: float = 3.0, steps: int = 120, seed: int = 1, verbose: bool = True) -> dict:
    env = E.TactileInsertionEnv(seed=seed)
    obs = env.reset(seed=seed)
    hole = env.last_info["true_hole_xy"] + np.array([offset_mm * 1e-3, 0.0])
    out = {"max_F": 0.0, "dropped": False, "max_slip": 0.0}
    for i in range(steps):
        ee = obs["state"][:3]
        dxy = hole - ee[:2]
        a = np.array([dxy[0], dxy[1], -dz_mm * 1e-3 if i > 15 else 0.0])
        obs, r, term, trunc, info = env.step(a.astype(np.float32))
        rel = env._peg_in_hand() - env._peg_in_hand0
        out["max_F"] = max(out["max_F"], float(np.linalg.norm(obs["wrist_ft"][:3])))
        out["max_slip"] = max(out["max_slip"], info["peg_slip_m"])
        if verbose and (i % 5 == 0):
            print(i, "depth", round(info["insertion_depth_m"], 4), "F", np.round(obs["wrist_ft"][:3], 1),
                  "T", np.round(obs["wrist_ft"][3:], 2), "rel_mm", np.round(rel * 1e3, 3),
                  "w", round(float(obs["state"][3]) * 1e3, 3), "tz", round(float(env._target[2]), 4),
                  "ncon", env.data.ncon)
        if info["peg_dropped"]:
            out["dropped"] = True
            if verbose:
                print("DROPPED at", i, "rel_mm", np.round(rel * 1e3, 2))
            break
    out["final_touch"] = np.round(obs["touch_taxels"], 2).tolist()
    out["final_depth"] = info["insertion_depth_m"]
    out["success"] = info["success"]
    return out


if __name__ == "__main__":
    dz = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
    off = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
    print(run(dz, off))
