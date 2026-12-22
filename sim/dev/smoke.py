"""Quick smoke run: build, reset, descend onto the fixture, print sensor readings."""
from __future__ import annotations

import time

import numpy as np

from sim import constants as C
from sim import env as E


def main() -> None:
    t0 = time.perf_counter()
    env = E.TactileInsertionEnv(seed=0)
    print("build_s", round(time.perf_counter() - t0, 2))
    t0 = time.perf_counter()
    obs = env.reset(seed=0)
    print("reset_s", round(time.perf_counter() - t0, 3))
    for k, v in obs.items():
        print(k, v.shape, v.dtype, np.round(v, 4))
    print("ft_baseline", np.round(env._ft_baseline, 3))
    print("touch_baseline", np.round(env._touch_baseline, 2))
    print("info", env.last_info)
    print("ncon", env.data.ncon, "q_start", np.round(env._q_start, 3))

    # zero actions
    for _ in range(40):
        obs, r, term, trunc, info = env.step(np.zeros(3, dtype=np.float32))
    print("after 40 zero steps: ee", obs["state"], "slip", info["peg_slip_m"], "depth", info["insertion_depth_m"])
    print("  touch", np.round(obs["touch_taxels"], 3))
    print("  ft", np.round(obs["wrist_ft"], 3))

    # oracle: move over the true hole, then descend
    hole = info["true_hole_xy"]
    for i in range(120):
        ee = obs["state"][:3]
        dxy = hole - ee[:2]
        if np.linalg.norm(dxy) > 2e-4 and i < 30:
            a = np.array([dxy[0], dxy[1], 0.0])
        else:
            a = np.array([dxy[0], dxy[1], -0.002])
        obs, r, term, trunc, info = env.step(a.astype(np.float32))
        if i % 10 == 0 or term:
            print(i, "ee", np.round(obs["state"], 4), "depth", round(info["insertion_depth_m"], 4),
                  "F", np.round(obs["wrist_ft"][:3], 2), "peak", round(info["peak_wrist_force_n"], 1),
                  "contact", info["contact_made"], "slip", round(info["peg_slip_m"], 5))
        if term:
            print("SUCCESS at step", i)
            break

    # offset descent: must rest on the surface
    obs = env.reset(seed=1)
    info = env.last_info
    hole = info["true_hole_xy"] + np.array([0.003, 0.0])
    for i in range(100):
        ee = obs["state"][:3]
        dxy = hole - ee[:2]
        a = np.array([dxy[0], dxy[1], -0.002 if i > 20 else 0.0])
        obs, r, term, trunc, info = env.step(a.astype(np.float32))
        if i % 10 == 0:
            print(i, "depth", round(info["insertion_depth_m"], 4), "F", np.round(obs["wrist_ft"], 2),
                  "peak", round(info["peak_wrist_force_n"], 1), "slip", round(info["peg_slip_m"], 5))
    print("  touch", np.round(obs["touch_taxels"], 2))
    print("offset result: success", info["success"], "depth", info["insertion_depth_m"])

    # throughput
    obs = env.reset(seed=2)
    t0 = time.perf_counter()
    n = 200
    for _ in range(n):
        env.step(np.zeros(3, dtype=np.float32))
    dt = time.perf_counter() - t0
    print("steps_per_s", round(n / dt, 1))


if __name__ == "__main__":
    main()
