"""Acceptance measurements for the Cartesian controller.

Run from the repo root::

    python -m control.acceptance            # all tests, writes control/acceptance_results.json
    python -m control.acceptance --quick    # free-space tests only (no file written)

All tests use the bare Menagerie Panda with a test ``ee_site`` (see ``control/testing.py``),
not the task scene. Random draws use ``numpy.random.default_rng`` with fixed seeds.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import mujoco
import numpy as np

from control.cartesian import ARM_JOINT_NAMES, EE_SITE_NAME, CartesianController
from control.ik import pose_error
from control.testing import build_test_model, geom_contact_force, reset_home

PHYSICS_SUBSTEPS = 25  # CONTRACTS.md §1: 20 Hz control, 500 Hz physics
ACTION_LIMIT_M = 0.005  # CONTRACTS.md §2: per-step displacement limit per axis
# Free-space workspace for the end-effector site (base frame, metres).
WS_LO = np.array([0.35, -0.20, 0.15])
WS_HI = np.array([0.65, 0.20, 0.45])
POS_TOL_M = 1e-3
ROT_TOL_DEG = 0.5
OUT_PATH = Path("control") / "acceptance_results.json"


def _site_error(ctrl: CartesianController, pos: np.ndarray, quat: np.ndarray) -> tuple[float, float]:
    """Position error (m) and orientation error (deg) of the site at the current qpos."""
    p, q = ctrl.ee_pose()
    err = pose_error(p, q, pos, quat)
    return float(np.linalg.norm(err[:3])), float(np.degrees(np.linalg.norm(err[3:])))


def _stats(values: list[float], scale: float = 1.0) -> dict:
    a = np.asarray(values, dtype=float) * scale
    return {
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p95": float(np.percentile(a, 95)),
        "max": float(a.max()),
    }


def _control_step(model, data, ctrl: CartesianController, pos, quat) -> np.ndarray:
    u = ctrl.command(pos, quat)
    data.ctrl[ctrl.actuator_ids] = u
    for _ in range(PHYSICS_SUBSTEPS):
        mujoco.mj_step(model, data)
    return u


def _limits_ok(ctrl: CartesianController, tol: float) -> bool:
    q = ctrl.joint_positions()
    rng = ctrl.model.jnt_range[ctrl.joint_ids]
    return bool(np.all(q >= rng[:, 0] - tol) and np.all(q <= rng[:, 1] + tol))


def test_ik_convergence(n_targets: int = 200, seed: int = 0, max_calls: int = 20) -> dict:
    """Solver diagnostic (kinematic, ideal joint tracking): from the ready pose, apply the IK
    solution of each call directly to qpos and count calls until the pose error is inside
    tolerance. Each call may move a joint by at most ``max_call_step`` (0.2 rad), so a far
    target needs several calls; the count after 5 calls is reported next to the total."""
    model, data = build_test_model()
    ctrl = CartesianController(model, data, EE_SITE_NAME, ARM_JOINT_NAMES)
    _, quat_down = ctrl.ee_pose()
    rng = np.random.default_rng(seed)
    targets = rng.uniform(WS_LO, WS_HI, size=(n_targets, 3))

    pos_err, rot_err, pos_err_5, calls_needed, dist = [], [], [], [], []
    limit_violations = 0
    nonfinite = 0
    n_within_5 = 0
    for target in targets:
        reset_home(model, data)
        dist.append(float(np.linalg.norm(target - ctrl.ee_pose()[0])))
        needed = None
        for call in range(1, max_calls + 1):
            q = ctrl.solve(target, quat_down)
            nonfinite += int(not np.all(np.isfinite(q)))
            data.qpos[ctrl.qpos_adr] = q
            limit_violations += int(not _limits_ok(ctrl, 0.0))
            e_p, e_r = _site_error(ctrl, target, quat_down)
            if needed is None and e_p < POS_TOL_M and e_r < ROT_TOL_DEG:
                needed = call
            if call == 5:
                pos_err_5.append(e_p)
                n_within_5 += int(e_p < POS_TOL_M and e_r < ROT_TOL_DEG)
        pos_err.append(e_p)
        rot_err.append(e_r)
        calls_needed.append(needed)
    n_converged = int(sum(c is not None for c in calls_needed))
    return {
        "description": "solver diagnostic: kinematic IK convergence from the ready pose to far "
        "workspace targets, ideal joint tracking, each call limited to 0.2 rad per joint",
        "n_targets": n_targets,
        "seed": seed,
        "workspace_lo_m": WS_LO.tolist(),
        "workspace_hi_m": WS_HI.tolist(),
        "max_calls": max_calls,
        "move_distance_mm": _stats(dist, 1e3),
        "n_converged": n_converged,
        "calls_needed": _stats([float(c) for c in calls_needed if c is not None]),
        "n_within_tolerance_after_5_calls": n_within_5,
        "pos_err_mm_after_5_calls": _stats(pos_err_5, 1e3),
        "final_pos_err_mm": _stats(pos_err, 1e3),
        "final_rot_err_deg": _stats(rot_err),
        "joint_limit_violations": limit_violations,
        "nonfinite_outputs": nonfinite,
        "pass": bool(n_converged == n_targets and limit_violations == 0 and nonfinite == 0),
    }


def test_free_space_physics(n_targets: int = 200, seed: int = 1, settle_steps: int = 20) -> dict:
    """Closed-loop physics test with the Menagerie actuators. For each random workspace pose:
    settle there, then command a target displaced by up to +/- ACTION_LIMIT_M per axis (the
    largest step the environment can request) and measure the error after 5 control steps."""
    model, data = build_test_model()
    ctrl = CartesianController(model, data, EE_SITE_NAME, ARM_JOINT_NAMES)
    _, quat_down = ctrl.ee_pose()
    rng = np.random.default_rng(seed)
    starts = rng.uniform(WS_LO, WS_HI, size=(n_targets, 3))
    disps = rng.uniform(-ACTION_LIMIT_M, ACTION_LIMIT_M, size=(n_targets, 3))

    pos_err, rot_err, hold_err, disp_norm = [], [], [], []
    limit_violations = 0
    nonfinite = 0
    for start, disp in zip(starts, disps):
        reset_home(model, data)
        for _ in range(8):  # place the arm at the start pose kinematically
            data.qpos[ctrl.qpos_adr] = ctrl.solve(start, quat_down)
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        for _ in range(settle_steps):
            _control_step(model, data, ctrl, start, quat_down)
        hold_err.append(_site_error(ctrl, start, quat_down)[0])

        target = start + disp
        for _ in range(5):
            u = _control_step(model, data, ctrl, target, quat_down)
            nonfinite += int(not (np.all(np.isfinite(u)) and np.all(np.isfinite(data.qpos))))
            limit_violations += int(not _limits_ok(ctrl, 0.0))
        e_p, e_r = _site_error(ctrl, target, quat_down)
        pos_err.append(e_p)
        rot_err.append(e_r)
        disp_norm.append(float(np.linalg.norm(disp)))
    n_pass = int(sum(p < POS_TOL_M and r < ROT_TOL_DEG for p, r in zip(pos_err, rot_err)))
    return {
        "description": "closed-loop physics with the Menagerie position actuators: settle at a "
        "random workspace pose, step the target by up to +/-5 mm per axis, measure after "
        "5 control steps (0.25 s)",
        "n_targets": n_targets,
        "seed": seed,
        "settle_control_steps": settle_steps,
        "step_size_mm": _stats(disp_norm, 1e3),
        "n_within_tolerance_after_5_steps": n_pass,
        "pos_err_mm_after_5_steps": _stats(pos_err, 1e3),
        "rot_err_deg_after_5_steps": _stats(rot_err),
        "hold_pos_err_mm_before_step": _stats(hold_err, 1e3),
        "joint_limit_violations": limit_violations,
        "nonfinite_outputs": nonfinite,
        "pass": bool(n_pass == n_targets and limit_violations == 0 and nonfinite == 0),
    }


def test_large_moves(n_targets: int = 20, seed: int = 4, max_steps: int = 60) -> dict:
    """Informative: control steps needed to reach a far workspace target from the ready pose
    with the real actuator dynamics (not an acceptance criterion)."""
    model, data = build_test_model()
    ctrl = CartesianController(model, data, EE_SITE_NAME, ARM_JOINT_NAMES)
    _, quat_down = ctrl.ee_pose()
    rng = np.random.default_rng(seed)
    targets = rng.uniform(WS_LO, WS_HI, size=(n_targets, 3))
    steps_needed, dist, err_after_5 = [], [], []
    for target in targets:
        reset_home(model, data)
        dist.append(float(np.linalg.norm(target - ctrl.ee_pose()[0])))
        needed = max_steps + 1
        for step in range(1, max_steps + 1):
            _control_step(model, data, ctrl, target, quat_down)
            e_p, e_r = _site_error(ctrl, target, quat_down)
            if step == 5:
                err_after_5.append(e_p)
            if e_p < POS_TOL_M and e_r < ROT_TOL_DEG:
                needed = step
                break
        steps_needed.append(needed)
    return {
        "description": "far targets commanded in one jump from the ready pose, closed-loop "
        "physics; control steps until < 1 mm and < 0.5 deg (informative only)",
        "n_targets": n_targets,
        "seed": seed,
        "max_steps_allowed": max_steps,
        "move_distance_mm": _stats(dist, 1e3),
        "control_steps_needed": _stats([float(s) for s in steps_needed]),
        "n_not_reached": int(sum(s > max_steps for s in steps_needed)),
        "pos_err_mm_after_5_steps": _stats(err_after_5, 1e3),
    }


def _near_singular_targets(rng: np.random.Generator, n: int) -> tuple[np.ndarray, list[str]]:
    """Targets at or beyond the reach boundary, on the base axis, and far overhead."""
    shoulder = np.array([0.0, 0.0, 0.333])
    targets, kinds = [], []
    for i in range(n):
        kind = ("reach_boundary", "beyond_reach", "base_axis", "overhead", "low_far")[i % 5]
        if kind == "reach_boundary":
            az, el = rng.uniform(-1.0, 1.0), rng.uniform(-0.2, 0.6)
            r = rng.uniform(0.80, 0.88)
            p = shoulder + r * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        elif kind == "beyond_reach":
            az, el = rng.uniform(-1.0, 1.0), rng.uniform(-0.2, 0.6)
            r = rng.uniform(0.95, 1.30)
            p = shoulder + r * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        elif kind == "base_axis":
            p = np.array([rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), rng.uniform(0.5, 0.9)])
        elif kind == "overhead":
            p = np.array([rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), rng.uniform(1.0, 1.3)])
        else:
            p = np.array([rng.uniform(0.75, 0.90), rng.uniform(-0.3, 0.3), rng.uniform(0.0, 0.1)])
        targets.append(p)
        kinds.append(kind)
    return np.array(targets), kinds


def test_near_singular(n_targets: int = 50, seed: int = 2, kin_calls: int = 40, phys_steps: int = 20) -> dict:
    """Near-singular and unreachable targets: no NaNs, joint limits respected, step cap respected."""
    model, data = build_test_model()
    ctrl = CartesianController(model, data, EE_SITE_NAME, ARM_JOINT_NAMES)
    _, quat_down = ctrl.ee_pose()
    rng = np.random.default_rng(seed)
    targets, kinds = _near_singular_targets(rng, n_targets)
    jrange = model.jnt_range[ctrl.joint_ids]

    nonfinite = 0
    kin_limit_violations = 0
    phys_limit_violations = 0
    ctrl_range_violations = 0
    max_call_step = 0.0
    max_phys_excess = 0.0
    sigma_min_seen, damping_seen = [], []
    damped_targets = 0
    for target in targets:
        # Kinematic: exact joint-limit and step-cap check on the IK solution.
        reset_home(model, data)
        target_damped = False
        for _ in range(kin_calls):
            q_before = ctrl.joint_positions()
            q = ctrl.solve(target, quat_down)
            nonfinite += int(not np.all(np.isfinite(q)))
            max_call_step = max(max_call_step, float(np.max(np.abs(q - q_before))))
            data.qpos[ctrl.qpos_adr] = q
            kin_limit_violations += int(not _limits_ok(ctrl, 0.0))
            sigma_min_seen.append(ctrl.last_sigma_min)
            damping_seen.append(ctrl.last_damping_sq)
            target_damped = target_damped or ctrl.last_damping_sq > 0.0
        damped_targets += int(target_damped)

        # Physics: the same target through the actuators.
        reset_home(model, data)
        for _ in range(phys_steps):
            u = _control_step(model, data, ctrl, target, quat_down)
            nonfinite += int(not (np.all(np.isfinite(u)) and np.all(np.isfinite(data.qpos))))
            ctrl_range_violations += int(np.any(u < ctrl.u_lo) or np.any(u > ctrl.u_hi))
            q = ctrl.joint_positions()
            excess = float(max(np.max(jrange[:, 0] - q), np.max(q - jrange[:, 1]), 0.0))
            max_phys_excess = max(max_phys_excess, excess)
            phys_limit_violations += int(excess > 0.0)
    return {
        "description": "near-singular and unreachable targets (reach boundary, beyond reach, "
        "base axis, overhead, low and far), kinematic and closed-loop physics",
        "n_targets": n_targets,
        "seed": seed,
        "target_kinds": sorted(set(kinds)),
        "kinematic_calls_per_target": kin_calls,
        "physics_control_steps_per_target": phys_steps,
        "nonfinite_outputs": nonfinite,
        "kinematic_joint_limit_violations": kin_limit_violations,
        "physics_joint_limit_violations": phys_limit_violations,
        "physics_max_joint_limit_excess_rad": max_phys_excess,
        "ctrl_range_violations": ctrl_range_violations,
        "max_joint_change_per_call_rad": max_call_step,
        "max_joint_change_allowed_per_call_rad": ctrl.max_call_step,
        "min_sigma_min": float(np.min(sigma_min_seen)),
        "max_damping_sq": float(np.max(damping_seen)),
        "targets_where_damping_activated": damped_targets,
        "pass": bool(
            nonfinite == 0
            and kin_limit_violations == 0
            and phys_limit_violations == 0
            and ctrl_range_violations == 0
            and max_call_step <= ctrl.max_call_step + 1e-9
        ),
    }


def test_timing(n_calls: int = 2000, seed: int = 3) -> dict:
    """Wall time per call, measured on small random targets around the ready pose."""
    model, data = build_test_model()
    ctrl = CartesianController(model, data, EE_SITE_NAME, ARM_JOINT_NAMES)
    pos0, quat_down = ctrl.ee_pose()
    rng = np.random.default_rng(seed)
    offsets = rng.uniform(-ACTION_LIMIT_M, ACTION_LIMIT_M, size=(n_calls, 3))
    for off in offsets[:100]:  # warm-up
        ctrl.command(pos0 + off, quat_down)
    out = {}
    for name, fn in (
        ("command", lambda p: ctrl.command(p, quat_down)),
        ("command_with_force_limit", lambda p: ctrl.command_with_force_limit(p, quat_down, 5.0)),
        ("command_with_force_limit_over_limit", lambda p: ctrl.command_with_force_limit(p, quat_down, 50.0)),
    ):
        times = np.empty(n_calls)
        iters = np.empty(n_calls)
        for i, off in enumerate(offsets):
            t0 = time.perf_counter()
            fn(pos0 + off)
            times[i] = time.perf_counter() - t0
            iters[i] = ctrl.last_iters
        out[name] = {
            "mean_ms": float(times.mean() * 1e3),
            "median_ms": float(np.median(times) * 1e3),
            "p99_ms": float(np.percentile(times, 99) * 1e3),
            "max_ms": float(times.max() * 1e3),
            "mean_ik_iterations": float(iters.mean()),
        }
    out.update(
        {
            "description": "wall time per call on the bare Menagerie Panda model (the task scene "
            "has more bodies), single process on a machine shared with other jobs",
            "n_calls": n_calls,
            "seed": seed,
            "pass": bool(out["command"]["mean_ms"] < 1.0 and out["command_with_force_limit"]["mean_ms"] < 1.0),
        }
    )
    return out


def test_force_limit(limit_n: float = 40.0, descend_mm_per_step: float = 1.0, n_steps: int = 80) -> dict:
    """Press a probe on a rigid table while a constant downward action is applied.

    Three modes:
    * ``unlimited``: ``command`` with a blindly integrated target.
    * ``force_limited``: ``command_with_force_limit`` with a blindly integrated target
      (isolates the controller's own behaviour).
    * ``force_limited_with_target_rule``: ``command_with_force_limit`` plus the target
      integration rule of CONTRACTS.md §10.4 (a negative dz is not added to the target
      while the force is above the limit). This is how the environment uses it.
    """
    results = {}
    table_z = 0.10
    modes = ("unlimited", "force_limited", "force_limited_with_target_rule")
    for mode in modes:
        model, data = build_test_model(with_table=True, table_top_z=table_z)
        ctrl = CartesianController(model, data, EE_SITE_NAME, ARM_JOINT_NAMES)
        _, quat_down = ctrl.ee_pose()
        start = np.array([0.5, 0.0, table_z + 0.012 + 0.010])  # probe bottom 10 mm above the table
        for _ in range(8):
            data.qpos[ctrl.qpos_adr] = ctrl.solve(start, quat_down)
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        ctrl.reset()
        for _ in range(20):
            _control_step(model, data, ctrl, start, quat_down)

        target = start.copy()
        forces, cmd_z = [], []
        force = geom_contact_force(model, data, "probe")
        substep_peak = 0.0
        for _ in range(n_steps):
            if not (mode == "force_limited_with_target_rule" and force > limit_n):
                target[2] -= descend_mm_per_step * 1e-3
            if mode == "unlimited":
                u = ctrl.command(target, quat_down)
            else:
                u = ctrl.command_with_force_limit(target, quat_down, force, limit_n=limit_n)
            cmd_z.append(ctrl._last_cmd_z)
            data.ctrl[ctrl.actuator_ids] = u
            for _ in range(PHYSICS_SUBSTEPS):
                mujoco.mj_step(model, data)
                # mj_step leaves contact forces from the start of the step; refresh them.
                mujoco.mj_forward(model, data)
                substep_peak = max(substep_peak, geom_contact_force(model, data, "probe"))
            force = geom_contact_force(model, data, "probe")
            forces.append(force)
        over = [i for i, f in enumerate(forces) if f > limit_n]
        results[mode] = {
            "final_force_n": float(forces[-1]),
            "peak_force_n_at_control_steps": float(max(forces)),
            "peak_force_n_any_substep": float(substep_peak),
            "first_step_over_limit": int(over[0]) if over else None,
            "n_steps_over_limit": len(over),
            "final_commanded_z_below_table_mm": float((table_z + 0.012 - cmd_z[-1]) * 1e3),
            "final_requested_z_below_table_mm": float((table_z + 0.012 - target[2]) * 1e3),
        }
    lim = results["force_limited"]
    unl = results["unlimited"]
    results.update(
        {
            "description": "probe sphere pressed on a rigid table by a constant downward action "
            "of 1 mm per control step for 80 steps; force = contact force magnitude on the probe",
            "limit_n": limit_n,
            "descend_mm_per_step": descend_mm_per_step,
            "n_steps": n_steps,
            "pass": bool(
                lim["final_commanded_z_below_table_mm"] < lim["final_requested_z_below_table_mm"]
                and lim["final_force_n"] < unl["final_force_n"]
                and results["force_limited_with_target_rule"]["peak_force_n_at_control_steps"]
                < unl["peak_force_n_at_control_steps"]
            ),
        }
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="free-space tests only, no file written")
    args = parser.parse_args()

    results: dict = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model": "MuJoCo Menagerie franka_emika_panda/panda.xml + test ee_site (control/testing.py)",
        "mujoco_version": mujoco.__version__,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
    }
    tests = [("ik_convergence", test_ik_convergence), ("free_space_physics", test_free_space_physics)]
    if not args.quick:
        tests += [
            ("near_singular", test_near_singular),
            ("timing", test_timing),
            ("force_limit", test_force_limit),
            ("large_moves", test_large_moves),
        ]
    for name, fn in tests:
        t0 = time.perf_counter()
        results[name] = fn()
        results[name]["wall_s"] = round(time.perf_counter() - t0, 2)
        print(f"[{name}] {json.dumps(results[name])}", flush=True)
    results["all_pass"] = bool(all(results[n].get("pass", True) for n, _ in tests))
    print(f"all_pass = {results['all_pass']}")
    if not args.quick:
        OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")
        print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
