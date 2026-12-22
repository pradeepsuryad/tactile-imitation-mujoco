"""A kinematic stand-in for the environment, for fast tests of the harness.

It has the same interface as ``sim.env.TactileInsertionEnv`` (docs/PROTOCOL.md §2)
but no physics: the peg is blocked by a flat surface unless it is within
``CAPTURE_TOL_M`` of the hole, in which case it can go down. It lets the
runner, the resume logic and the summary be tested in milliseconds without
MuJoCo. It is **not** the task: ``eval.run_all --mock_env`` refuses to write
into ``results/`` (docs/PROTOCOL.md §10.7).
"""
from __future__ import annotations

import numpy as np

NOMINAL_XY = (0.50, 0.00)
XY_RANGE_M = 0.010
SURFACE_Z_M = 0.100
PEG_BOTTOM_BELOW_EE_M = 0.050
START_Z_M = 0.180
HOLE_DEPTH_M = 0.030
SUCCESS_DEPTH_M = 0.015
ACTION_LIMIT_M = 0.005
CAPTURE_TOL_M = 0.0015
FORCE_LIMIT_N = 60.0
PRESS_STIFFNESS_N_PER_M = 4000.0


class MockInsertionEnv:
    """Kinematic stand-in with the ``TactileInsertionEnv`` interface."""

    def __init__(self, seed: int, noise_sigma_mm: float = 2.0, render: bool = False, max_steps: int = 300):
        self._seed = int(seed)
        self.noise_sigma_mm = float(noise_sigma_mm)
        self.max_steps = int(max_steps)
        self.reset(self._seed)

    def reset(self, seed: int | None = None) -> dict:
        rng = np.random.default_rng(self._seed if seed is None else int(seed))
        self._true = np.array(NOMINAL_XY) + rng.uniform(-XY_RANGE_M, XY_RANGE_M, size=2)
        self._est = self._true + rng.normal(0.0, self.noise_sigma_mm / 1000.0, size=2)
        self._pos = np.array([NOMINAL_XY[0], NOMINAL_XY[1], START_Z_M])
        self._steps = 0
        self._peak = 0.0
        self._contact = False
        self._violation = False
        self._fz = 0.0
        return self._obs()

    def _obs(self) -> dict:
        return {
            "state": np.array([*self._pos, 0.02], dtype=np.float32),
            "hole_estimate": self._est.astype(np.float32),
            "touch_taxels": np.full(18, 0.5 + 0.05 * self._fz, dtype=np.float32),
            "wrist_ft": np.array([0.0, 0.0, self._fz, 0.0, 0.0, 0.0], dtype=np.float32),
        }

    def _depth(self) -> float:
        return float(SURFACE_Z_M - (self._pos[2] - PEG_BOTTOM_BELOW_EE_M))

    def step(self, action: np.ndarray) -> tuple[dict, float, bool, bool, dict]:
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(3), -ACTION_LIMIT_M, ACTION_LIMIT_M)
        inside = self._depth() > 0.0
        if not inside:  # the hole walls hold the peg's xy once it is in
            self._pos[:2] += a[:2]
        aligned = bool(np.max(np.abs(self._pos[:2] - self._true)) < CAPTURE_TOL_M)
        z_min = SURFACE_Z_M + PEG_BOTTOM_BELOW_EE_M - (HOLE_DEPTH_M if (aligned or inside) else 0.0)
        z_cmd = self._pos[2] + a[2]
        self._fz = min(40.0, PRESS_STIFFNESS_N_PER_M * max(0.0, z_min - z_cmd))
        self._pos[2] = max(z_cmd, z_min)
        self._steps += 1
        self._contact = self._contact or self._fz > 0.0
        self._peak = max(self._peak, self._fz)
        self._violation = self._violation or self._fz > FORCE_LIMIT_N
        depth = self._depth()
        success = depth >= SUCCESS_DEPTH_M
        info = {
            "success": bool(success),
            "insertion_depth_m": depth,
            "peak_wrist_force_n": float(self._peak),
            "force_violation": bool(self._violation),
            "contact_made": bool(self._contact),
            "true_hole_xy": self._true.copy(),
        }
        return self._obs(), float(success), bool(success), bool(self._steps >= self.max_steps and not success), info

    def render_frame(self) -> None:
        return None
