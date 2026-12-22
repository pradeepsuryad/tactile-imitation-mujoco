"""Acceptance checks for the simulation environment.

Run from the repo root:  python -m sim.acceptance [--quick]
Writes sim/acceptance_results.json. Every check uses fixed seeds.

The "oracle" tests read info["true_hole_xy"]. That is allowed here because
this is a test of the physics, not a policy: nothing in this file produces
observations, datasets or actions for training.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time

import mujoco
import numpy as np

from sim import constants as C
from sim.env import TactileInsertionEnv

OUT_PATH = "sim/acceptance_results.json"
ZERO = np.zeros(3, dtype=np.float32)


def _descend(env: TactileInsertionEnv, xy_goal: np.ndarray, dz_m: float, max_steps: int,
             stop_on_success: bool = True) -> dict:
    """Servo xy to `xy_goal`, wait 10 steps, then descend at `dz_m` per step."""
    obs = env._obs()
    info = env.last_info
    log = {"max_force_n": 0.0, "max_abs_taxel_n": 0.0, "steps": 0}
    for i in range(max_steps):
        dxy = xy_goal - obs["state"][:2]
        a = np.array([dxy[0], dxy[1], -dz_m if i >= 10 else 0.0], dtype=np.float32)
        obs, _, term, _, info = env.step(a)
        log["max_force_n"] = max(log["max_force_n"], float(np.linalg.norm(obs["wrist_ft"][:3])))
        log["max_abs_taxel_n"] = max(log["max_abs_taxel_n"], float(np.abs(obs["touch_taxels"]).max()))
        log["steps"] = i + 1
        if term and stop_on_success:
            break
    log.update(success=bool(info["success"]), depth_m=float(info["insertion_depth_m"]),
               peg_dropped=bool(info["peg_dropped"]), contact_made=bool(info["contact_made"]),
               peak_wrist_force_n=float(info["peak_wrist_force_n"]),
               final_wrist_ft=[float(v) for v in obs["wrist_ft"]],
               final_taxels=[float(v) for v in obs["touch_taxels"]])
    return log


def check_grasp_hold(env: TactileInsertionEnv, n_resets: int, n_steps: int) -> dict:
    """Peg stays grasped through zero-action steps; free-space sensor readings stay near zero."""
    max_slip, final_slip, max_taxel, max_force, dropped = [], [], [], [], 0
    for seed in range(n_resets):
        env.reset(seed=seed)
        ep_slip = ep_tax = ep_f = 0.0
        info = env.last_info
        for _ in range(n_steps):
            obs, _, _, _, info = env.step(ZERO)
            ep_slip = max(ep_slip, info["peg_slip_m"])
            ep_tax = max(ep_tax, float(np.abs(obs["touch_taxels"]).max()))
            ep_f = max(ep_f, float(np.linalg.norm(obs["wrist_ft"][:3])))
        dropped += int(info["peg_dropped"])
        max_slip.append(ep_slip)
        final_slip.append(info["peg_slip_m"])
        max_taxel.append(ep_tax)
        max_force.append(ep_f)
    return {
        "n_resets": n_resets, "n_steps": n_steps, "seeds": f"0..{n_resets - 1}",
        "n_dropped": dropped,
        "max_slip_mm_worst": 1e3 * float(np.max(max_slip)),
        "max_slip_mm_median": 1e3 * float(np.median(max_slip)),
        "final_slip_mm_worst": 1e3 * float(np.max(final_slip)),
        "n_slip_over_1mm": int(np.sum(np.array(max_slip) > 1e-3)),
        "free_space_max_abs_taxel_n_worst": float(np.max(max_taxel)),
        "free_space_max_abs_taxel_n_median": float(np.median(max_taxel)),
        "free_space_max_wrist_force_n_worst": float(np.max(max_force)),
        "pass": bool(dropped == 0 and np.max(max_slip) < 1e-3),
    }


def check_grasp_motion(env: TactileInsertionEnv, n_resets: int, n_steps: int, scale: float) -> dict:
    """Peg displacement in the hand under uniformly random free-space actions that change
    every step (a shaking test, harsher than any smooth trajectory). Informative only.

    Also records the observation maxima (clipped, CONTRACTS.md §10.16) next to the
    unclipped sensor maxima, and how many steps had at least one saturated channel."""
    max_slip, max_taxel, max_taxel_raw, dropped = [], [], [], 0
    obs_max = {"touch_taxels": 0.0, "wrist_force": 0.0, "wrist_torque": 0.0}
    raw_max = {"touch_taxels": 0.0, "wrist_force": 0.0, "wrist_torque": 0.0}
    n_sat_steps = n_total = 0
    for seed in range(n_resets):
        obs = env.reset(seed=2000 + seed)
        rng = np.random.default_rng(2000 + seed)
        ep_slip = ep_tax = ep_raw = 0.0
        info = env.last_info
        for _ in range(n_steps):
            a = rng.uniform(-C.ACTION_LIMIT_M, C.ACTION_LIMIT_M, size=3) * scale
            a[2] = abs(a[2]) if obs["state"][2] < C.EE_START_Z_M else a[2]     # stay above the fixture
            obs, _, _, _, info = env.step(a.astype(np.float32))
            ep_slip = max(ep_slip, info["peg_slip_m"])
            ep_tax = max(ep_tax, float(np.abs(obs["touch_taxels"]).max()))
            raw_t, raw_ft = np.abs(env._touch_filtered), np.abs(env._ft_filtered)
            ep_raw = max(ep_raw, float(raw_t.max()))
            for k, o, r in (("touch_taxels", np.abs(obs["touch_taxels"]), raw_t),
                            ("wrist_force", np.abs(obs["wrist_ft"][:3]), raw_ft[:3]),
                            ("wrist_torque", np.abs(obs["wrist_ft"][3:]), raw_ft[3:])):
                obs_max[k] = max(obs_max[k], float(o.max()))
                raw_max[k] = max(raw_max[k], float(r.max()))
            n_total += 1
            n_sat_steps += int(raw_t.max() > C.TAXEL_RANGE_N or raw_ft[:3].max() > C.WRIST_FORCE_RANGE_N
                               or raw_ft[3:].max() > C.WRIST_TORQUE_RANGE_NM)
        dropped += int(info["peg_dropped"])
        max_slip.append(ep_slip)
        max_taxel.append(ep_tax)
        max_taxel_raw.append(ep_raw)
    return {"action_range_mm": 1e3 * C.ACTION_LIMIT_M * scale,
            "n_resets": n_resets, "n_steps": n_steps, "seeds": f"2000..{2000 + n_resets - 1}",
            "n_dropped": dropped, "max_slip_mm_worst": 1e3 * float(np.max(max_slip)),
            "max_slip_mm_median": 1e3 * float(np.median(max_slip)),
            "n_slip_over_1mm": int(np.sum(np.array(max_slip) > 1e-3)),
            "max_abs_taxel_n_worst": float(np.max(max_taxel)),
            "max_abs_taxel_n_median": float(np.median(max_taxel)),
            "max_abs_taxel_unclipped_n_worst": float(np.max(max_taxel_raw)),
            "max_abs_taxel_unclipped_n_median": float(np.median(max_taxel_raw)),
            "obs_max_abs": obs_max, "unclipped_max_abs": raw_max,
            "n_steps_with_saturated_channel": int(n_sat_steps), "n_steps_total": int(n_total)}


def check_saturation(env: TactileInsertionEnv, n_resets: int, n_steps: int = C.MAX_STEPS) -> dict:
    """CONTRACTS.md §10.16: under +-2 mm random actions every observation value lies inside
    its saturation range (taxels, wrist force, wrist torque)."""
    row = check_grasp_motion(env, n_resets, n_steps, 0.4)
    lim = {"touch_taxels": C.TAXEL_RANGE_N, "wrist_force": C.WRIST_FORCE_RANGE_N,
           "wrist_torque": C.WRIST_TORQUE_RANGE_NM}
    ok = all(row["obs_max_abs"][k] <= lim[k] for k in lim)
    return {"ranges": lim, **row, "pass": bool(ok)}


def check_lateral_load(env: TactileInsertionEnv, force_n: float = 20.0) -> list[dict]:
    """External force applied at the peg's centre of mass for 2 s, then released (informative)."""
    rows = []
    for name, vec in (("+x", [1, 0, 0]), ("-x", [-1, 0, 0]), ("+y", [0, 1, 0]), ("-y", [0, -1, 0]),
                      ("+z", [0, 0, 1])):
        env.reset(seed=300)
        env.data.xfrc_applied[env._peg_body, :3] = force_n * np.array(vec, dtype=float)
        slip = 0.0
        for _ in range(40):
            obs, _, _, _, info = env.step(ZERO)
            slip = max(slip, info["peg_slip_m"])
        measured = [float(v) for v in obs["wrist_ft"][:3]]
        env.data.xfrc_applied[env._peg_body, :3] = 0.0
        for _ in range(20):
            obs, _, _, _, info = env.step(ZERO)
        rows.append({"direction": name, "force_n": force_n, "max_slip_mm": 1e3 * slip,
                     "residual_slip_mm": 1e3 * info["peg_slip_m"], "peg_dropped": bool(info["peg_dropped"]),
                     "wrist_force_measured_n": measured})
    return rows


def check_taxel_response(env: TactileInsertionEnv) -> dict:
    """Taxels and wrist F/T before and after the peg is pressed on the fixture rim."""
    env.reset(seed=500)
    for _ in range(20):
        obs, _, _, _, info = env.step(ZERO)
    free = {"max_abs_taxel_n": float(np.abs(obs["touch_taxels"]).max()),
            "wrist_force_n": float(np.linalg.norm(obs["wrist_ft"][:3]))}
    raw_baseline = [float(v) for v in env._touch_baseline]
    goal = info["true_hole_xy"] + np.array([0.0, 0.003])
    log = _descend(env, goal, dz_m=0.00025, max_steps=200, stop_on_success=False)
    n_loaded = int(sum(v > 1.0 for v in raw_baseline))
    need = 6 if C.PAD_LAYOUT == "flat" else C.N_TAXELS
    return {"seed": 500, "offset_mm": [0.0, 3.0], "descent_mm_per_step": 0.25,
            "raw_taxel_baseline_n": raw_baseline, "n_taxels_loaded_at_rest": n_loaded,
            "min_raw_taxel_baseline_n": float(min(raw_baseline)),
            "n_taxels_changed_over_0p5n_when_pressed": int(sum(abs(v) > 0.5 for v in log["final_taxels"])),
            "all_expected_taxels_loaded": bool(n_loaded >= need), "free_space": free,
            "pressed": {k: log[k] for k in ("max_abs_taxel_n", "max_force_n", "final_wrist_ft",
                                            "final_taxels", "contact_made", "depth_m")},
            "pass": bool(free["max_abs_taxel_n"] < C.CONTACT_TAXEL_THRESHOLD_N and log["max_abs_taxel_n"] > 1.0
                         and n_loaded >= need)}


def check_insertion(env: TactileInsertionEnv, n_resets: int, dz_m: float = 0.001) -> dict:
    """Straight-down descent at the true hole xy must insert; 3 mm off must not."""
    oracle, offset = [], []
    for i in range(n_resets):
        seed = 1000 + i
        env.reset(seed=seed)
        oracle.append(_descend(env, env.last_info["true_hole_xy"].copy(), dz_m, max_steps=150))
        env.reset(seed=seed)
        ang = np.random.default_rng(seed).uniform(0.0, 2.0 * np.pi)
        goal = env.last_info["true_hole_xy"] + 0.003 * np.array([np.cos(ang), np.sin(ang)])
        offset.append(_descend(env, goal, dz_m, max_steps=150))

    def _summ(logs: list[dict]) -> dict:
        return {"n": len(logs), "n_success": int(sum(l["success"] for l in logs)),
                "success_rate": float(np.mean([l["success"] for l in logs])),
                "n_peg_dropped": int(sum(l["peg_dropped"] for l in logs)),
                "median_steps": float(np.median([l["steps"] for l in logs])),
                "mean_peak_wrist_force_n": float(np.mean([l["peak_wrist_force_n"] for l in logs])),
                "max_peak_wrist_force_n": float(np.max([l["peak_wrist_force_n"] for l in logs])),
                "max_depth_mm": 1e3 * float(np.max([l["depth_m"] for l in logs])),
                "min_depth_mm": 1e3 * float(np.min([l["depth_m"] for l in logs]))}

    o, f = _summ(oracle), _summ(offset)
    return {"seeds": f"1000..{1000 + n_resets - 1}", "descent_mm_per_step": 1e3 * dz_m,
            "oracle_xy": o, "offset_3mm_random_direction": f,
            "pass": bool(o["success_rate"] >= 0.95 and f["n_success"] == 0)}


def check_contact_speed(env: TactileInsertionEnv) -> list[dict]:
    """Peak filtered wrist force when descending onto the rim at different speeds (informative)."""
    rows = []
    for dz_mm in (0.25, 0.5, 1.0, 2.0):
        env.reset(seed=700)
        goal = env.last_info["true_hole_xy"] + np.array([0.003, 0.0])
        log = _descend(env, goal, dz_mm * 1e-3, max_steps=int(40 / dz_mm) + 60, stop_on_success=False)
        rows.append({"descent_mm_per_step": dz_mm, "peak_wrist_force_n": log["peak_wrist_force_n"],
                     "final_force_n": float(np.linalg.norm(log["final_wrist_ft"][:3])),
                     "peg_dropped": log["peg_dropped"]})
    return rows


def _rollout(env: TactileInsertionEnv, seed: int, n_steps: int) -> list[np.ndarray]:
    obs = env.reset(seed=seed)
    rng = np.random.default_rng(7)
    out = [np.concatenate([obs[k] for k in ("state", "hole_estimate", "touch_taxels", "wrist_ft")])]
    for _ in range(n_steps):
        a = np.array([rng.uniform(-0.002, 0.002), rng.uniform(-0.002, 0.002), -0.001], dtype=np.float32)
        obs, _, _, _, _ = env.step(a)
        out.append(np.concatenate([obs[k] for k in ("state", "hole_estimate", "touch_taxels", "wrist_ft")]))
    return out


def check_determinism(n_steps: int = 50) -> dict:
    """Same seed gives bit-identical observations: across instances and across re-resets."""
    a = TactileInsertionEnv(seed=0)
    b = TactileInsertionEnv(seed=99)
    ra = _rollout(a, 123, n_steps)
    rb = _rollout(b, 123, n_steps)
    _rollout(a, 5, 20)                       # dirty the instance, then repeat
    rc = _rollout(a, 123, n_steps)
    across = all(np.array_equal(x, y) for x, y in zip(ra, rb))
    rereset = all(np.array_equal(x, y) for x, y in zip(ra, rc))
    other = _rollout(b, 124, n_steps)
    differs = not all(np.array_equal(x, y) for x, y in zip(ra, other))
    return {"n_steps": n_steps, "identical_across_instances": bool(across),
            "identical_after_re_reset": bool(rereset), "different_seed_differs": bool(differs),
            "contact_reached_in_rollout": bool(a.last_info["contact_made"]),
            "pass": bool(across and rereset and differs)}


def check_throughput(env: TactileInsertionEnv, n_steps: int = 300) -> dict:
    rates = []
    for seed in range(3):
        env.reset(seed=seed)
        t0 = time.perf_counter()
        for _ in range(n_steps):
            env.step(ZERO)
        rates.append(n_steps / (time.perf_counter() - t0))
    env.reset(seed=3)
    goal = env.last_info["true_hole_xy"] + np.array([0.003, 0.0])
    _descend(env, goal, 0.0005, max_steps=90, stop_on_success=False)
    t0 = time.perf_counter()
    for _ in range(n_steps):
        env.step(ZERO)
    in_contact = n_steps / (time.perf_counter() - t0)
    t0 = time.perf_counter()
    for seed in range(10):
        env.reset(seed=seed)
    reset_s = (time.perf_counter() - t0) / 10
    return {"free_space_steps_per_s": [float(r) for r in rates],
            "free_space_steps_per_s_min": float(min(rates)),
            "in_contact_steps_per_s": float(in_contact),
            "reset_s": float(reset_s),
            "processes": 1, "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "note": "single process on a machine shared with other jobs; re-measure on an idle machine",
            "pass": bool(min(min(rates), in_contact) >= 300.0)}


def check_contract(env: TactileInsertionEnv) -> dict:
    obs = env.reset(seed=11)
    obs2, reward, term, trunc, info = env.step(ZERO)
    shapes = {"state": (4,), "hole_estimate": (2,), "touch_taxels": (18,), "wrist_ft": (6,)}
    ok = set(obs) == set(shapes) and set(obs2) == set(shapes)
    for o in (obs, obs2):
        for k, s in shapes.items():
            ok = ok and o[k].shape == s and o[k].dtype == np.float32
    required = ("success", "insertion_depth_m", "peak_wrist_force_n", "force_violation", "contact_made",
                "true_hole_xy")
    ok = ok and all(k in info for k in required)
    ok = ok and isinstance(reward, float) and isinstance(term, bool) and isinstance(trunc, bool)
    big = np.array([1.0, -1.0, 1.0], dtype=np.float32)
    before = obs2["state"][:3].copy()
    for _ in range(10):
        o, *_ = env.step(big)
    moved = o["state"][:3] - before
    clipped = bool(np.all(np.abs(moved) <= 10 * C.ACTION_LIMIT_M + 1e-4))
    env2 = TactileInsertionEnv(seed=0, max_steps=5)
    env2.reset(seed=0)
    truncs = [env2.step(ZERO)[3] for _ in range(5)]
    return {"obs_keys_shapes_dtypes_ok": bool(ok), "action_clipped": clipped,
            "moved_after_10_oversized_actions_m": [float(v) for v in moved],
            "truncated_at_max_steps": bool(truncs == [False] * 4 + [True]),
            "pass": bool(ok and clipped and truncs == [False] * 4 + [True])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer resets (development only)")
    args = ap.parse_args()
    n_hold, n_ins = (5, 5) if args.quick else (100, 50)

    env = TactileInsertionEnv(seed=0)
    t0 = time.perf_counter()
    res: dict = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "quick": bool(args.quick),
        "pad_layout": C.PAD_LAYOUT,
        "mujoco": mujoco.__version__, "python": platform.python_version(),
        "geometry": {"peg_radius_mm": 1e3 * C.PEG_RADIUS_M, "hole_side_mm": 1e3 * C.HOLE_SIDE_M,
                     "clearance_mm": 1e3 * C.CLEARANCE_M, "hole_top_z_m": C.HOLE_TOP_Z_M,
                     "peg_bottom_below_ee_m": C.PEG_BOTTOM_BELOW_EE_M},
    }
    res["contract"] = check_contract(env)
    print("contract", res["contract"], flush=True)
    res["determinism"] = check_determinism()
    print("determinism", res["determinism"], flush=True)
    res["throughput"] = check_throughput(env)
    print("throughput", res["throughput"], flush=True)
    res["taxel_response"] = check_taxel_response(env)
    print("taxel_response", res["taxel_response"], flush=True)
    res["contact_speed"] = check_contact_speed(env)
    print("contact_speed", res["contact_speed"], flush=True)
    res["insertion"] = check_insertion(env, n_ins)
    print("insertion", res["insertion"], flush=True)
    res["grasp_hold"] = check_grasp_hold(env, n_hold, C.MAX_STEPS)
    print("grasp_hold", res["grasp_hold"], flush=True)
    res["saturation"] = check_saturation(env, 4 if args.quick else 20)
    print("saturation", res["saturation"], flush=True)
    res["all_pass"] = bool(all(res[k]["pass"] for k in
                               ("contract", "determinism", "throughput", "taxel_response", "insertion",
                                "grasp_hold", "saturation")))
    out = OUT_PATH if not args.quick else "logs/sim_acceptance_quick.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)

    def _dump() -> None:
        res["wall_s"] = time.perf_counter() - t0
        with open(out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)

    _dump()                                   # required checks are on disk before the informative ones
    print("required checks written:", out, "all_pass", res["all_pass"], flush=True)
    res["lateral_load"] = check_lateral_load(env)
    print("lateral_load", res["lateral_load"], flush=True)
    n_motion = max(2, n_hold // 5)
    sat = res["saturation"]                   # the +-2 mm row is the saturation run when the counts match
    res["grasp_motion"] = [
        {k: v for k, v in sat.items() if k not in ("ranges", "pass")}
        if (s == 0.4 and sat["n_resets"] == n_motion) else check_grasp_motion(env, n_motion, C.MAX_STEPS, s)
        for s in (0.2, 0.4, 1.0)]
    print("grasp_motion", res["grasp_motion"], flush=True)
    _dump()
    print("wrote", out, "all_pass", res["all_pass"], "wall_s", round(res["wall_s"], 1))


if __name__ == "__main__":
    main()
