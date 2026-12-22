"""Diagnose grasp behaviour under random free-space actions; list contacts; time mj_step."""
from __future__ import annotations

import sys
import time

import mujoco
import numpy as np

from sim import constants as C
from sim import env as E


def contacts(env) -> None:
    m, d = env.model, env.data
    for i in range(d.ncon):
        c = d.contact[i]
        print("   ", m.geom(c.geom1).name or c.geom1, "|", m.geom(c.geom2).name or c.geom2,
              "dist_um", round(c.dist * 1e6, 1), "dim", c.dim)


if __name__ == "__main__":
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    env = E.TactileInsertionEnv(seed=0)
    obs = env.reset(seed=2000)
    print("contacts at rest:", env.data.ncon)
    contacts(env)
    t0 = time.perf_counter()
    for _ in range(2000):
        mujoco.mj_step(env.model, env.data)
    print("bare mj_step us:", round((time.perf_counter() - t0) / 2000 * 1e6, 1))
    obs = env.reset(seed=2000)
    rng = np.random.default_rng(2000)
    worst = 0.0
    for i in range(300):
        a = rng.uniform(-C.ACTION_LIMIT_M, C.ACTION_LIMIT_M, size=3) * scale
        a[2] = abs(a[2]) if obs["state"][2] < C.EE_START_Z_M else a[2]
        obs, _, _, _, info = env.step(a.astype(np.float32))
        mx = float(np.abs(obs["touch_taxels"]).max())
        if mx > worst * 1.5 + 1.0 or i % 50 == 0:
            worst = max(worst, mx)
            rel = env._peg_in_hand() - env._peg_in_hand0
            axis = env.data.xmat[env._peg_body].reshape(3, 3)[:, 2]
            print(i, "max|tax|", round(mx, 2), "F", np.round(obs["wrist_ft"][:3], 1), "raw_peak",
                  round(info["peak_wrist_force_raw_n"], 1), "w_mm", round(float(obs["state"][3]) * 1e3, 3),
                  "fingers", np.round(env.data.qpos[env._fin_qadr] * 1e3, 3), "rel_mm", np.round(rel * 1e3, 3),
                  "tilt_mrad", np.round(axis[:2] * 1e3, 2), "ncon", env.data.ncon,
                  "ee_err_mm", np.round((env._target - obs["state"][:3]) * 1e3, 2))
            print("    taxels", np.round(obs["touch_taxels"], 1))
    print("final slip mm", info["peg_slip_m"] * 1e3, "dropped", info["peg_dropped"])
