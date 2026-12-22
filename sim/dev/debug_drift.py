"""Free-space sensor drift after reset, for a given settle time."""
from __future__ import annotations

import sys

import numpy as np

from sim import constants as C
from sim import env as E

if __name__ == "__main__":
    for settle in [float(a) for a in sys.argv[1:]] or [0.5]:
        C.SETTLE_TIME_S = settle
        env = E.TactileInsertionEnv(seed=0)
        env.reset(seed=0)
        print("settle", settle, "baseline L", np.round(env._touch_baseline[[1, 4, 7]], 3),
              "R", np.round(env._touch_baseline[[10, 13, 16]], 3))
        for i in range(300):
            obs, _, _, _, info = env.step(np.zeros(3, dtype=np.float32))
            if i in (0, 4, 9, 19, 39, 99, 299):
                print("  step", i + 1, "max|taxel|", round(float(np.abs(obs["touch_taxels"]).max()), 4),
                      "|F|", round(float(np.linalg.norm(obs["wrist_ft"][:3])), 5),
                      "slip_um", round(info["peg_slip_m"] * 1e6, 2))
