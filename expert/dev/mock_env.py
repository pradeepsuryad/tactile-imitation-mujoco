"""Kinematic stand-in for the insertion environment, for unit-testing the expert's logic only.

No physics engine: the end effector follows the commanded target with a first-order lag,
the fixture's top is a stiff spring, and the peg drops when it is inside the square opening.
Nothing produced with this class is ever written to ``data/`` or ``results/``.
"""
from __future__ import annotations

import numpy as np

from sim.constants import (ACTION_LIMIT_M, CLEARANCE_M, CONTROLLER_FORCE_LIMIT_N, HOLE_DEPTH_M,
                           HOLE_NOMINAL_XY, HOLE_TOP_Z_M, HOLE_XY_RANGE_M, MAX_STEPS,
                           PEG_BOTTOM_BELOW_EE_M, PEG_RADIUS_M, START_CLEARANCE_M, SUCCESS_DEPTH_M)

_STIFFNESS_N_PER_M = 15000.0
_FRICTION = 0.3
_FT_LEVER_M = 0.1029 + PEG_BOTTOM_BELOW_EE_M
_SENSOR_FROM_BASE = np.eye(3)      # wrench reported in base-frame axes, as in the real environment


class MockInsertionEnv:
    def __init__(self, seed: int, noise_sigma_mm: float = 2.0, max_steps: int = MAX_STEPS) -> None:
        self._seed = seed
        self.noise_sigma_m = noise_sigma_mm * 1e-3
        self.max_steps = max_steps
        self.reset(seed)

    def reset(self, seed: int | None = None) -> dict:
        rng = np.random.default_rng(self._seed if seed is None else seed)
        self._hole = np.asarray(HOLE_NOMINAL_XY) + rng.uniform(-HOLE_XY_RANGE_M, HOLE_XY_RANGE_M, 2)
        self._estimate = self._hole + rng.normal(0.0, self.noise_sigma_m, 2)
        start_z = HOLE_TOP_Z_M + START_CLEARANCE_M + PEG_BOTTOM_BELOW_EE_M
        self._target = np.array([HOLE_NOMINAL_XY[0], HOLE_NOMINAL_XY[1], start_z])
        self._ee = self._target.copy()
        self._wrench = np.zeros(6)
        self._steps = 0
        self._peak = 0.0
        self._contact = False
        return self._obs()

    def _obs(self) -> dict:
        load = abs(self._wrench[2])
        taxels = np.full(18, 7.0) + 0.05 * load
        return {"state": np.array([*self._ee, 0.02], dtype=np.float32),
                "hole_estimate": self._estimate.astype(np.float32),
                "touch_taxels": taxels.astype(np.float32),
                "wrist_ft": self._wrench.astype(np.float32)}

    def step(self, action: np.ndarray):
        act = np.clip(np.asarray(action, dtype=np.float64), -ACTION_LIMIT_M, ACTION_LIMIT_M)
        if np.linalg.norm(self._wrench[:3]) > CONTROLLER_FORCE_LIMIT_N and act[2] < 0.0:
            act[2] = 0.0
        self._target = self._target + act
        prev_xy = self._ee[:2].copy()
        ee = self._ee + 0.7 * (self._target - self._ee)

        surface_z = HOLE_TOP_Z_M + PEG_BOTTOM_BELOW_EE_M
        offset = ee[:2] - self._hole
        depth_before = surface_z - self._ee[2]
        if depth_before > 1e-4:                       # captured by the walls
            ee[:2] = self._hole + np.clip(offset, -CLEARANCE_M, CLEARANCE_M)
            offset = ee[:2] - self._hole
        over_hole = bool(np.all(np.abs(offset) < CLEARANCE_M))
        floor_z = surface_z - HOLE_DEPTH_M if over_hole else surface_z
        force_base = np.zeros(3)
        torque_base = np.zeros(3)
        if ee[2] < floor_z:
            normal = _STIFFNESS_N_PER_M * (floor_z - self._target[2]) if self._target[2] < floor_z else 1.0
            ee[2] = floor_z
            slide = ee[:2] - prev_xy
            speed = float(np.linalg.norm(slide))
            friction = -_FRICTION * normal * slide / speed if speed > 1e-6 else np.zeros(2)
            force_base = np.array([friction[0], friction[1], normal])
            norm = float(np.linalg.norm(offset))
            cop = 0.85 * PEG_RADIUS_M * offset / norm if (norm > CLEARANCE_M and not over_hole) else np.zeros(2)
            lever = np.array([cop[0], cop[1], -_FT_LEVER_M])
            torque_base = np.cross(lever, force_base)
            self._contact = True
        self._ee = ee
        self._wrench = np.concatenate([_SENSOR_FROM_BASE @ force_base, _SENSOR_FROM_BASE @ torque_base])
        self._steps += 1
        self._peak = max(self._peak, float(np.linalg.norm(force_base)))
        depth = max(0.0, surface_z - ee[2])
        success = depth >= SUCCESS_DEPTH_M
        info = {"success": success, "insertion_depth_m": depth, "peak_wrist_force_n": self._peak,
                "force_violation": self._peak > 60.0, "contact_made": self._contact}
        return self._obs(), float(success), success, self._steps >= self.max_steps, info
