"""Development probe for three env changes: depth freeze after a drop, substep
contact flag, and the cost of the substep contact check. Prints JSON."""
from __future__ import annotations

import json
import time

import mujoco
import numpy as np

from sim import constants as C
from sim.env import TactileInsertionEnv

ZERO = np.zeros(3, dtype=np.float32)


def peg_only_contact(env: TactileInsertionEnv) -> bool:
    """The previous rule: peg geom against fixture or table, current contacts only."""
    d = env.data
    g = d.contact.geom[: d.ncon]
    env_mask = env._contact_class == 1
    p0, p1 = g[:, 0] == env._peg_geom, g[:, 1] == env._peg_geom
    return bool(np.any(p0 & env_mask[g[:, 1]]) or np.any(p1 & env_mask[g[:, 0]]))


def drop_into_hole(env: TactileInsertionEnv) -> dict:
    """Move the peg out of the hand and into the hole, 20 mm deep: the drop must be
    detected, success must stay false and the depth must stay frozen."""
    env.reset(seed=0)
    d, m = env.data, env.model
    hole = env.last_info["true_hole_xy"]
    adr = env._peg_qadr
    d.qpos[adr:adr + 3] = [hole[0], hole[1], C.HOLE_TOP_Z_M - 0.020 + C.PEG_LENGTH_M / 2.0]
    d.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]
    d.qvel[m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "peg_free")]:][:6] = 0.0
    mujoco.mj_forward(m, d)
    depths, succ, dropped = [], [], []
    for _ in range(40):
        _, _, term, _, info = env.step(np.array([0.0, 0.0, 0.003], dtype=np.float32))
        depths.append(info["insertion_depth_m"])
        succ.append(info["success"])
        dropped.append(info["peg_dropped"])
    live_depth = float(C.HOLE_TOP_Z_M - env._peg_bottom()[2])
    return {"dropped_first_step": bool(dropped[0]), "dropped_all": bool(all(dropped)),
            "any_success": bool(any(succ)), "depth_first_m": depths[0],
            "depth_frozen": bool(all(x == depths[0] for x in depths)),
            "live_depth_end_m": live_depth}


def drop_off_table(env: TactileInsertionEnv) -> dict:
    """Move the peg beyond the table edge so it falls freely: depth must stay bounded."""
    env.reset(seed=1)
    d = env.data
    adr = env._peg_qadr
    d.qpos[adr:adr + 3] = [3.0, 3.0, 0.3]
    mujoco.mj_forward(env.model, d)
    info = env.last_info
    for _ in range(300):
        _, _, _, trunc, info = env.step(ZERO)
        if trunc:
            break
    return {"steps": info["steps"], "peg_dropped": info["peg_dropped"], "success": info["success"],
            "insertion_depth_m": info["insertion_depth_m"],
            "live_depth_m": float(C.HOLE_TOP_Z_M - env._peg_bottom()[2])}


def first_contact(env: TactileInsertionEnv, dz_mm: float) -> dict:
    """Blind descent onto the rim: control step at which the new flag latches versus the
    step at which the old end-of-step peg-only rule would have fired."""
    env.reset(seed=700)
    goal = env.last_info["true_hole_xy"] + np.array([0.003, 0.0])
    obs = env._obs()
    new_step = old_step = None
    for i in range(int(40 / dz_mm) + 20):
        dxy = goal - obs["state"][:2]
        a = np.array([dxy[0], dxy[1], -dz_mm * 1e-3 if i >= 10 else 0.0], dtype=np.float32)
        obs, _, _, _, info = env.step(a)
        if new_step is None and info["contact_made"]:
            new_step = i + 1
        if old_step is None and peg_only_contact(env):
            old_step = i + 1
        if new_step and old_step:
            break
    return {"descent_mm_per_step": dz_mm, "new_flag_step": new_step, "old_rule_step": old_step}


def check_cost(env: TactileInsertionEnv, n: int = 20000) -> dict:
    env.reset(seed=2)
    for _ in range(5):
        env.step(ZERO)
    t0 = time.perf_counter()
    for _ in range(n):
        env._gripper_touching_environment()
    per_call = (time.perf_counter() - t0) / n
    t0 = time.perf_counter()
    for _ in range(200):
        env._advance(env.data.ctrl[env._arm_act].copy(), track_contact=False)
    t_off = (time.perf_counter() - t0) / 200
    env._contact_made = False
    t0 = time.perf_counter()
    for _ in range(200):
        env._advance(env.data.ctrl[env._arm_act].copy(), track_contact=True)
    t_on = (time.perf_counter() - t0) / 200
    return {"ncon_free_space": int(env.data.ncon), "check_us_per_call": 1e6 * per_call,
            "advance_ms_without_check": 1e3 * t_off, "advance_ms_with_check": 1e3 * t_on}


def main() -> None:
    env = TactileInsertionEnv(seed=0)
    out = {"drop_into_hole": drop_into_hole(env), "drop_off_table": drop_off_table(env),
           "first_contact": [first_contact(env, s) for s in (0.5, 2.0)], "cost": check_cost(env)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
