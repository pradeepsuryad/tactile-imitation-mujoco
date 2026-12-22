"""Cartesian end-effector controller for the Panda arm (CONTRACTS.md §3, §10.3, §10.4).

``CartesianController.command`` turns a Cartesian pose target for the end-effector
site into joint position targets for the arm's position actuators, using a few
damped-least-squares IK iterations from the current joint positions.

Usage::

    ctrl = CartesianController(model, data, "ee_site", ARM_JOINT_NAMES)
    pos0, quat0 = ctrl.ee_pose()                       # hold this orientation
    u = ctrl.command_with_force_limit(target_pos, quat0, wrist_force_n)
    data.ctrl[ctrl.actuator_ids] = u                   # then step the physics

Notes
-----
* The controller never modifies ``data``. Kinematics are evaluated on a private
  scratch ``MjData`` at the current ``data.qpos``.
* Gravity feed-forward: the Menagerie Panda actuators are plain joint PD loops
  (``tau = kp (u - q) - kd qdot``) with no gravity compensation, so holding a pose
  leaves a steady-state sag of ``tau_gravity / kp`` (millimetres at the end
  effector). The returned target is therefore offset by ``tau_gravity / kp``,
  which makes the actuator supply the gravity torque. Any gravity compensation
  already present in the model (``gravcomp``) is subtracted first.
"""
from __future__ import annotations

from typing import Sequence

import mujoco
import numpy as np

from control.ik import MAX_JOINT_STEP_RAD, NULLSPACE_GAIN, dls_step, pose_error

# Arm joint names in the MuJoCo Menagerie Panda model.
ARM_JOINT_NAMES: list[str] = [f"joint{i}" for i in range(1, 8)]
# Name of the end-effector site the scene must provide (CONTRACTS.md §10.3).
EE_SITE_NAME: str = "ee_site"
# Ready pose of the Panda (the Menagerie "home" keyframe); used as the null-space posture.
READY_QPOS: np.ndarray = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])

# IK iterations per command() call.
MAX_IK_ITERS: int = 5
# Early-exit tolerances for the IK loop.
POS_TOL_M: float = 1e-6
ROT_TOL_RAD: float = 1e-5
# Margin kept from the joint limits (rad).
JOINT_LIMIT_MARGIN_RAD: float = 1e-3


class CartesianController:
    """Damped-least-squares Cartesian controller (SE(3) error, adaptive damping,
    null-space posture bias, joint-limit clamping)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        ee_site: str,
        joint_names: Sequence[str],
        *,
        q_ready: np.ndarray | None = None,
        max_iters: int = MAX_IK_ITERS,
        max_call_step: float = MAX_JOINT_STEP_RAD,
        gravity_feedforward: bool = True,
    ) -> None:
        """
        Args:
            model, data: the MuJoCo model and the live data the controller reads.
            ee_site: name of the end-effector site.
            joint_names: arm joints, base to tip. Each must be a hinge or slide joint
                driven by exactly one joint-transmission actuator.
            q_ready: null-space posture; defaults to the Panda ready pose for a
                7-joint arm, otherwise to the joint positions at construction.
            max_iters: IK iterations per call.
            max_call_step: largest joint change (rad) one call may request, relative to the
                current joint positions.
            gravity_feedforward: offset the returned targets by ``tau_gravity / kp``.
        """
        self.model = model
        self.data = data
        self.max_iters = int(max_iters)
        self.max_call_step = float(max_call_step)

        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, ee_site)
        if self.site_id < 0:
            raise ValueError(f"site '{ee_site}' not found in the model")

        joint_ids: list[int] = []
        for name in joint_names:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise ValueError(f"joint '{name}' not found in the model")
            if int(model.jnt_type[jid]) not in (
                int(mujoco.mjtJoint.mjJNT_HINGE),
                int(mujoco.mjtJoint.mjJNT_SLIDE),
            ):
                raise ValueError(f"joint '{name}' must be a hinge or slide joint")
            joint_ids.append(jid)
        self.joint_ids = np.array(joint_ids, dtype=int)
        self.n = len(joint_ids)
        self.qpos_adr = model.jnt_qposadr[self.joint_ids].astype(int)
        self.dof_adr = model.jnt_dofadr[self.joint_ids].astype(int)

        # Joint limits (with a small margin); unlimited joints get +/- inf.
        limited = model.jnt_limited[self.joint_ids].astype(bool)
        rng = model.jnt_range[self.joint_ids]
        self.q_lo = np.where(limited, rng[:, 0] + JOINT_LIMIT_MARGIN_RAD, -np.inf)
        self.q_hi = np.where(limited, rng[:, 1] - JOINT_LIMIT_MARGIN_RAD, np.inf)

        # One joint-transmission actuator per arm joint, in joint order.
        act_ids: list[int] = []
        for name, jid in zip(joint_names, joint_ids):
            matches = [
                a
                for a in range(model.nu)
                if int(model.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT)
                and int(model.actuator_trnid[a, 0]) == jid
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"joint '{name}' needs exactly one joint actuator, found {len(matches)}"
                )
            act_ids.append(matches[0])
        self.actuator_ids = np.array(act_ids, dtype=int)

        ctrl_limited = model.actuator_ctrllimited[self.actuator_ids].astype(bool)
        crng = model.actuator_ctrlrange[self.actuator_ids]
        self.u_lo = np.where(ctrl_limited, crng[:, 0], -np.inf)
        self.u_hi = np.where(ctrl_limited, crng[:, 1], np.inf)

        # Position-servo stiffness of each actuator (tau = kp * u - kp * q - kd * qdot).
        kp = model.actuator_gainprm[self.actuator_ids, 0].copy()
        position_like = (kp > 0.0) & np.isclose(
            model.actuator_biasprm[self.actuator_ids, 1], -kp
        )
        self.kp = kp
        self._ff_scale = np.where(position_like, 1.0 / np.where(kp > 0.0, kp, 1.0), 0.0)
        self.gravity_feedforward = bool(gravity_feedforward) and bool(np.any(position_like))

        if q_ready is not None:
            self.q_ready = np.asarray(q_ready, dtype=np.float64).copy()
            if self.q_ready.shape != (self.n,):
                raise ValueError(f"q_ready must have shape ({self.n},)")
        elif self.n == READY_QPOS.size:
            self.q_ready = READY_QPOS.copy()
        else:
            self.q_ready = np.array(data.qpos[self.qpos_adr], dtype=np.float64)

        # Private workspace: kinematics are evaluated here, never on the live data.
        self._scratch = mujoco.MjData(model)
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))
        self._jac = np.zeros((6, self.n))
        self._quat = np.zeros(4)
        self._rne = np.zeros(model.nv)

        # Diagnostics from the most recent solve.
        self.last_sigma_min: float = float("nan")
        self.last_damping_sq: float = 0.0
        self.last_iters: int = 0
        # z of the most recent commanded target (used by the force-limited variant).
        self._last_cmd_z: float | None = None

    # ------------------------------------------------------------------ helpers
    def reset(self) -> None:
        """Forget the last commanded target. Call at the start of an episode."""
        self._last_cmd_z = None
        self.last_sigma_min = float("nan")
        self.last_damping_sq = 0.0
        self.last_iters = 0

    def joint_positions(self) -> np.ndarray:
        """Current arm joint positions, (n,)."""
        return np.array(self.data.qpos[self.qpos_adr], dtype=np.float64)

    def _sync_scratch(self) -> None:
        self._scratch.qpos[:] = self.data.qpos
        if self.model.nmocap:
            self._scratch.mocap_pos[:] = self.data.mocap_pos
            self._scratch.mocap_quat[:] = self.data.mocap_quat

    def _fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Site position, quaternion and (6, n) Jacobian at arm configuration ``q``."""
        m, d = self.model, self._scratch
        d.qpos[self.qpos_adr] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_jacSite(m, d, self._jacp, self._jacr, self.site_id)
        self._jac[:3] = self._jacp[:, self.dof_adr]
        self._jac[3:] = self._jacr[:, self.dof_adr]
        mujoco.mju_mat2Quat(self._quat, d.site_xmat[self.site_id])
        return d.site_xpos[self.site_id], self._quat, self._jac

    def ee_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """End-effector site pose at the current ``data.qpos``: ``(pos (3,), quat (4,) wxyz)``,
        world frame. Valid even if ``mj_forward`` has not been called since ``qpos`` changed."""
        self._sync_scratch()
        pos, quat, _ = self._fk(self.joint_positions())
        return pos.copy(), quat.copy()

    def gravity_torque(self) -> np.ndarray:
        """Joint torques (n,) the actuators must supply to hold the configuration last
        evaluated by the solver against gravity (net of any model ``gravcomp``)."""
        m, d = self.model, self._scratch
        # Scratch velocities are always zero, so RNE without accelerations is gravity only.
        mujoco.mj_rne(m, d, 0, self._rne)
        tau = self._rne[self.dof_adr].copy()
        if m.ngravcomp:
            mujoco.mj_passive(m, d)
            tau -= d.qfrc_gravcomp[self.dof_adr]
        return tau

    # ------------------------------------------------------------------ solver
    def solve(self, target_pos: np.ndarray, target_quat: np.ndarray) -> np.ndarray:
        """Run up to ``max_iters`` damped-least-squares iterations from the current joint
        positions. Returns the IK joint solution (n,), without gravity feed-forward."""
        target_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
        target_quat = np.asarray(target_quat, dtype=np.float64).reshape(4)
        norm = float(np.linalg.norm(target_quat))
        if not np.isfinite(norm) or norm < 1e-9 or not np.all(np.isfinite(target_pos)):
            raise ValueError("target pose must be finite and target_quat non-zero")
        target_quat = target_quat / norm

        self._sync_scratch()
        q0 = self.joint_positions()
        q = q0
        iters = 0
        for it in range(self.max_iters):
            pos, quat, jac = self._fk(q)
            err = pose_error(pos, quat, target_pos, target_quat)
            if (
                it > 0
                and np.linalg.norm(err[:3]) < POS_TOL_M
                and np.linalg.norm(err[3:]) < ROT_TOL_RAD
            ):
                break
            # The posture term acts on the first iteration only; later iterations are
            # pure task-space corrections, so the returned solution is on target.
            q, self.last_sigma_min, self.last_damping_sq = dls_step(
                jac,
                err,
                q,
                self.q_ready,
                self.q_lo,
                self.q_hi,
                nullspace_gain=NULLSPACE_GAIN if it == 0 else 0.0,
            )
            iters += 1
            # Cap the total joint change of this call as well. With the Panda actuator
            # gains this bounds the joint speed a far target can produce (about 2 rad/s).
            total = q - q0
            biggest = float(np.max(np.abs(total)))
            if biggest > self.max_call_step:
                q = q0 + total * (self.max_call_step / biggest)
                break
        self.last_iters = iters
        return q

    # ------------------------------------------------------------------ public API
    def command(self, target_pos: np.ndarray, target_quat: np.ndarray) -> np.ndarray:
        """Damped-least-squares IK (SE(3) error, adaptive damping, null-space posture bias).

        Args:
            target_pos: (3,) end-effector site position target, world (base) frame, metres.
            target_quat: (4,) end-effector site orientation target, ``[w, x, y, z]``.

        Returns:
            (n,) joint position targets for the arm actuators, in ``joint_names`` order.
            Write them to ``data.ctrl[self.actuator_ids]``.
        """
        q_des = self.solve(target_pos, target_quat)
        u = q_des
        if self.gravity_feedforward:
            u = q_des + self._ff_scale * self.gravity_torque()
        self._last_cmd_z = float(np.asarray(target_pos, dtype=np.float64).reshape(3)[2])
        return np.clip(u, self.u_lo, self.u_hi)

    def command_with_force_limit(
        self,
        target_pos: np.ndarray,
        target_quat: np.ndarray,
        wrist_force_n: float,
        limit_n: float = 40.0,
    ) -> np.ndarray:
        """Like :meth:`command`, but stops further downward z motion while the wrist
        force magnitude exceeds ``limit_n``.

        While ``wrist_force_n > limit_n`` (or is not finite), the commanded z is not
        allowed to go below the z of the previous command; x, y and upward z motion
        pass through unchanged. Below the limit the target is used as given.

        Args:
            wrist_force_n: magnitude of the gravity-compensated wrist force (N).
            limit_n: force above which downward motion is blocked (N).
        """
        target = np.array(target_pos, dtype=np.float64).reshape(3)
        over_limit = (not np.isfinite(wrist_force_n)) or wrist_force_n > limit_n
        if over_limit:
            if self._last_cmd_z is None:
                hold_z = float(self.ee_pose()[0][2])
            else:
                hold_z = self._last_cmd_z
            if target[2] < hold_z:
                target[2] = hold_z
        return self.command(target, target_quat)
