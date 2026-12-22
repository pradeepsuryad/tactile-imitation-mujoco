"""Cartesian controller tests (docs/PROTOCOL.md §3, §10.4), on the bare Menagerie Panda.

One control step = write the returned joint targets to the arm actuators and advance the
physics by 25 steps of 0.002 s, exactly as the environment does.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.helpers import require, require_attr, require_menagerie

JOINTS = [f"joint{i}" for i in range(1, 8)]
SUBSTEPS = 25
EE_OFFSET_M = 0.1034  # hand frame to a point between the fingertips


class Rig:
    """Menagerie Panda with an `ee_site`, a controller, and a control-step helper."""

    def __init__(self):
        import mujoco

        self.mujoco = mujoco
        root = require_menagerie()
        cartesian = require("control.cartesian")
        controller_cls = require_attr(cartesian, ["CartesianController"])
        spec = mujoco.MjSpec.from_file(str(root / "panda.xml"))
        spec.option.timestep = 0.002
        hand = spec.body("hand") if hasattr(spec, "body") else spec.find_body("hand")
        hand.add_site(name="ee_site", pos=[0.0, 0.0, EE_OFFSET_M])
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self.joint_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in JOINTS]
        self.qadr = np.array([self.model.jnt_qposadr[j] for j in self.joint_ids])
        self.act_ids = np.array(
            [
                next(a for a in range(self.model.nu) if self.model.actuator_trnid[a, 0] == j)
                for j in self.joint_ids
            ]
        )
        self.controller = controller_cls(self.model, self.data, "ee_site", JOINTS)
        self.home()

    def home(self) -> None:
        mujoco = self.mujoco
        key = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        mujoco.mj_resetDataKeyframe(self.model, self.data, key)
        mujoco.mj_forward(self.model, self.data)
        if hasattr(self.controller, "reset"):
            self.controller.reset()

    def pos(self) -> np.ndarray:
        return self.data.site_xpos[self.site].copy()

    def quat(self) -> np.ndarray:
        q = np.zeros(4)
        self.mujoco.mju_mat2Quat(q, self.data.site_xmat[self.site])
        return q

    def rot_error_deg(self, target_quat: np.ndarray) -> float:
        dot = abs(float(np.dot(self.quat(), target_quat)))
        return float(np.degrees(2.0 * np.arccos(min(1.0, dot))))

    def control_step(self, target_pos, target_quat, force: float | None = None) -> np.ndarray:
        if force is None:
            u = self.controller.command(np.asarray(target_pos), np.asarray(target_quat))
        else:
            u = self.controller.command_with_force_limit(
                np.asarray(target_pos), np.asarray(target_quat), force, limit_n=40.0
            )
        u = np.asarray(u)
        self.data.ctrl[self.act_ids] = u
        for _ in range(SUBSTEPS):
            self.mujoco.mj_step(self.model, self.data)
        return u

    def joints_within_limits(self, margin: float = 1e-3) -> bool:
        q = self.data.qpos[self.qadr]
        rng = self.model.jnt_range[self.joint_ids]
        return bool(np.all(q >= rng[:, 0] - margin) and np.all(q <= rng[:, 1] + margin))


@pytest.fixture(scope="module")
def rig() -> Rig:
    return Rig()


def _move_to(rig: Rig, waypoint: np.ndarray, quat: np.ndarray, settle_steps: int = 12) -> np.ndarray:
    """Walk the target to a waypoint at 5 mm per control step, then hold to settle."""
    target = rig.pos()
    for _ in range(400):
        delta = waypoint - target
        dist = float(np.linalg.norm(delta))
        if dist < 1e-9:
            break
        target = target + delta * min(1.0, 0.005 / dist)
        rig.control_step(target, quat)
    for _ in range(settle_steps):
        rig.control_step(target, quat)
    return target


def test_command_returns_seven_finite_joint_targets(rig):
    rig.home()
    u = np.asarray(rig.controller.command(rig.pos(), rig.quat()))
    assert u.shape == (7,)
    assert np.all(np.isfinite(u))


def test_holds_the_home_pose(rig):
    rig.home()
    pos, quat = rig.pos(), rig.quat()
    for _ in range(40):
        rig.control_step(pos, quat)
    assert np.linalg.norm(rig.pos() - pos) < 1e-3, "the arm drifts while holding a fixed target"
    assert rig.rot_error_deg(quat) < 1.0


def test_free_space_reach_under_1mm_within_5_steps_over_50_targets(rig):
    """50 random targets across the workspace, each a random displacement of up to 5 mm per axis
    (the largest target change one env step can make, docs/PROTOCOL.md §2) from a settled pose."""
    rig.home()
    quat = rig.quat()
    rng = np.random.default_rng(0)
    low = np.array([0.40, -0.12, 0.16])
    high = np.array([0.62, 0.12, 0.45])
    errors, rot_errors = [], []
    for _ in range(50):
        waypoint = rng.uniform(low, high)
        target = _move_to(rig, waypoint, quat)
        target = target + rng.uniform(-0.005, 0.005, size=3)
        for _ in range(5):
            u = rig.control_step(target, quat)
            assert np.all(np.isfinite(u))
        errors.append(float(np.linalg.norm(rig.pos() - target)))
        rot_errors.append(rig.rot_error_deg(quat))
        assert rig.joints_within_limits()
    errors_mm = 1000.0 * np.array(errors)
    assert errors_mm.max() < 1.0, (
        f"reach error after 5 control steps: max {errors_mm.max():.3f} mm, "
        f"mean {errors_mm.mean():.3f} mm, {int(np.sum(errors_mm >= 1.0))}/50 targets at or above 1 mm"
    )
    assert max(rot_errors) < 1.0, f"orientation error up to {max(rot_errors):.2f} deg"


def test_no_nan_near_singularities(rig):
    """Targets at and beyond full reach, above the base axis, and far behind the base."""
    rig.home()
    quat = rig.quat()
    targets = [
        [0.85, 0.0, 0.30], [0.95, 0.0, 0.40], [1.50, 0.0, 0.30], [0.0, 0.0, 1.30],
        [0.02, 0.0, 0.80], [0.0, 0.01, 0.60], [-0.60, 0.0, 0.40], [0.60, 0.60, 0.60],
        [0.30, 0.0, -0.20], [0.0, 0.90, 0.10],
    ]
    rng = np.random.default_rng(1)
    targets += [list(rng.uniform([-1.2, -1.2, -0.2], [1.2, 1.2, 1.4])) for _ in range(40)]
    for target in targets:
        rig.home()
        for _ in range(8):
            u = rig.control_step(np.array(target), quat)
            assert np.all(np.isfinite(u)), f"non-finite joint target for {target}"
        assert np.all(np.isfinite(rig.data.qpos)), f"non-finite state after target {target}"
        assert rig.joints_within_limits(margin=5e-3), f"joint limit exceeded for target {target}"


def test_no_nan_from_a_singular_start_configuration(rig):
    """Start with the elbow almost straight (joint 4 at its upper limit) and command a move."""
    mujoco = rig.mujoco
    rig.home()
    q = np.array([0.0, 0.3, 0.0, -0.08, 0.0, 0.4, 0.0])
    rig.data.qpos[rig.qadr] = q
    rig.data.qvel[:] = 0.0
    rig.data.ctrl[rig.act_ids] = q
    mujoco.mj_forward(rig.model, rig.data)
    if hasattr(rig.controller, "reset"):
        rig.controller.reset()
    quat = rig.quat()
    target = rig.pos() + np.array([0.0, 0.0, 0.05])
    for _ in range(10):
        u = rig.control_step(target, quat)
        assert np.all(np.isfinite(u))
    assert np.all(np.isfinite(rig.data.qpos))
    assert rig.joints_within_limits(margin=5e-3)


def test_force_limit_blocks_downward_motion_only(rig):
    """docs/PROTOCOL.md §10.4: above the limit, z may not go further down; x, y and upward z still move."""
    assert hasattr(rig.controller, "command_with_force_limit"), "docs/PROTOCOL.md §10.4 method missing"
    rig.home()
    quat = rig.quat()
    target = _move_to(rig, np.array([0.50, 0.0, 0.30]), quat)
    for _ in range(5):
        rig.control_step(target, quat, force=0.0)
    start = rig.pos()

    # Over the limit: push down and sideways for 10 steps.
    for _ in range(10):
        target = target + np.array([0.004, 0.0, -0.004])
        rig.control_step(target, quat, force=50.0)
    for _ in range(5):
        rig.control_step(target, quat, force=50.0)
    moved = rig.pos() - start
    assert moved[2] > -0.001, f"z dropped {-moved[2] * 1000:.2f} mm while the force was over the limit"
    assert moved[0] > 0.035, f"x moved only {moved[0] * 1000:.1f} mm of 40 mm while over the limit"

    # Over the limit, moving up is allowed.
    up_target = rig.pos() + np.array([0.0, 0.0, 0.010])
    for _ in range(8):
        rig.control_step(up_target, quat, force=50.0)
    assert rig.pos()[2] - (start[2] + moved[2]) > 0.008, "upward motion blocked while over the limit"

    # Under the limit: the same downward command goes through.
    before = rig.pos()
    down_target = before + np.array([0.0, 0.0, -0.010])
    for _ in range(8):
        rig.control_step(down_target, quat, force=5.0)
    assert before[2] - rig.pos()[2] > 0.008, "downward motion blocked while under the limit"
