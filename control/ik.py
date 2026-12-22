"""Damped-least-squares inverse kinematics on SE(3).

Pure numerical core used by :mod:`control.cartesian` (CONTRACTS.md §3).

Conventions
-----------
* Quaternions are MuJoCo order ``[w, x, y, z]``.
* The pose error is a 6-vector ``[dp, dtheta]`` in the world (base) frame:
  ``dp = p_target - p`` and ``dtheta = log(R_target R^T)`` as a rotation vector.
  This matches the Jacobian returned by ``mujoco.mj_jacSite`` (linear rows, then
  angular rows, both in the world frame).
"""
from __future__ import annotations

import mujoco
import numpy as np

# Damping schedule: lambda^2 = LAMBDA0^2 * (1 - (sigma_min / SIGMA_EPS)^2) when
# sigma_min < SIGMA_EPS, else 0.
LAMBDA0: float = 0.05
SIGMA_EPS: float = 0.04
# Gain of the null-space posture term (fraction of the posture error per step).
NULLSPACE_GAIN: float = 0.5
# Largest joint change allowed in one IK step (rad).
MAX_JOINT_STEP_RAD: float = 0.2


def pose_error(
    pos: np.ndarray,
    quat: np.ndarray,
    target_pos: np.ndarray,
    target_quat: np.ndarray,
) -> np.ndarray:
    """SE(3) error from the current pose to the target pose.

    Returns ``[dx, dy, dz, rx, ry, rz]``: position difference in metres and the
    log map of ``R_target R^T`` in radians (shortest rotation), world frame.
    """
    err = np.empty(6)
    err[:3] = np.asarray(target_pos, dtype=np.float64) - pos
    conj = np.empty(4)
    q_err = np.empty(4)
    rot = np.empty(3)
    mujoco.mju_negQuat(conj, np.asarray(quat, dtype=np.float64))
    mujoco.mju_mulQuat(q_err, np.asarray(target_quat, dtype=np.float64), conj)
    mujoco.mju_quat2Vel(rot, q_err, 1.0)
    err[3:] = rot
    return err


def adaptive_damping_sq(
    sigma_min: float, lambda0: float = LAMBDA0, eps: float = SIGMA_EPS
) -> float:
    """Squared damping factor that grows as the smallest singular value falls."""
    if sigma_min >= eps:
        return 0.0
    ratio = sigma_min / eps
    return lambda0 * lambda0 * (1.0 - ratio * ratio)


def dls_step(
    jac: np.ndarray,
    err: np.ndarray,
    q: np.ndarray,
    q_posture: np.ndarray,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    nullspace_gain: float = NULLSPACE_GAIN,
    lambda0: float = LAMBDA0,
    eps: float = SIGMA_EPS,
    max_step: float = MAX_JOINT_STEP_RAD,
) -> tuple[np.ndarray, float, float]:
    """One damped-least-squares step.

    ``dq = J^T (J J^T + lambda^2 I)^-1 err + (I - J^+ J) k (q_posture - q)``

    The step is scaled uniformly so that no joint moves more than ``max_step``
    (direction is preserved), then the result is clamped to ``[q_lo, q_hi]``.

    Args:
        jac: (6, n) site Jacobian (linear rows then angular rows).
        err: (6,) pose error from :func:`pose_error`.
        q: (n,) current joint positions.
        q_posture: (n,) posture the null-space term pulls toward.
        q_lo, q_hi: (n,) joint limits.
        nullspace_gain: posture gain; 0 disables the null-space term.

    Returns:
        ``(q_new, sigma_min, lambda_sq)``. If the step is not finite, ``q`` is
        returned unchanged.
    """
    u, s, vt = np.linalg.svd(jac, full_matrices=False)
    sigma_min = float(s[-1])
    lam2 = adaptive_damping_sq(sigma_min, lambda0, eps)

    denom = s * s + lam2
    # lam2 > 0 whenever a singular value is below eps, so denom > 0 unless the
    # Jacobian is exactly zero and lambda0 == 0; guard that case as well.
    denom = np.where(denom > 0.0, denom, np.inf)
    inv_s = s / denom
    dq = vt.T @ (inv_s * (u.T @ err))

    if nullspace_gain != 0.0:
        dq0 = nullspace_gain * (q_posture - q)
        # (I - J^+ J) dq0 with the damped pseudo-inverse: J^+ J = V diag(s^2/(s^2+lam2)) V^T
        dq += dq0 - vt.T @ ((s * inv_s) * (vt @ dq0))

    if not np.all(np.isfinite(dq)):
        return q.copy(), sigma_min, lam2

    biggest = float(np.max(np.abs(dq)))
    if biggest > max_step:
        dq *= max_step / biggest

    q_new = np.clip(q + dq, q_lo, q_hi)
    return q_new, sigma_min, lam2
