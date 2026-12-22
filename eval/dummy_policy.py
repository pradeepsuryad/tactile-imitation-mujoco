"""A hand-written stand-in policy for dry runs of the evaluation harness.

It exists only to exercise the rollout, the parallel runner and the summary
before trained checkpoints are available, and to measure simulator throughput.
It is **not** one of the evaluated policies: ``eval.run_all --dummy`` refuses
to write into ``results/`` (docs/PROTOCOL.md §10.7), and every record it produces
carries ``"policy_impl": "dummy"``.

Behaviour: move above the hole estimate, descend until contact, then spiral
outwards around the estimate with a light downward push. The ``touch`` variant
detects contact from the wrist force; the ``notouch`` variant only sees the
end-effector position and infers contact when the descent stalls.
"""
from __future__ import annotations

import math

import numpy as np

ACTION_LIMIT_M = 0.005  # same per-step clip as the environment (docs/PROTOCOL.md §2)


class DummyPolicy:
    """Deterministic scripted stand-in with the ``PolicyRunner`` interface (docs/PROTOCOL.md §7)."""

    def __init__(self, obs_mode: str = "touch", seed: int = 0):
        if obs_mode not in ("touch", "notouch"):
            raise ValueError(f"obs_mode must be 'touch' or 'notouch', got {obs_mode!r}")
        self.obs_mode = obs_mode
        self.seed = int(seed)
        self.pitch_m = 0.0010 + 0.00025 * (self.seed % 4)  # spiral spacing per turn
        self.reset()

    def reset(self) -> None:
        self._searching = False
        self._theta = 0.0
        self._stalled = 0
        self._prev_z: float | None = None

    def _contact(self, obs: dict, z: float) -> bool:
        if self.obs_mode == "touch":
            return float(np.linalg.norm(np.asarray(obs["wrist_ft"], dtype=np.float64)[:3])) > 2.0
        if self._prev_z is not None and (self._prev_z - z) < 0.0005:
            self._stalled += 1
        else:
            self._stalled = 0
        return self._stalled >= 3

    def act(self, obs: dict) -> np.ndarray:
        state = np.asarray(obs["state"], dtype=np.float64)
        est = np.asarray(obs["hole_estimate"], dtype=np.float64)
        xy, z = state[:2], float(state[2])
        err = est - xy
        dz = 0.0
        if not self._searching:
            target_xy = est
            if float(np.linalg.norm(err)) < 0.002:
                dz = -0.003
                if self._contact(obs, z):
                    self._searching = True
            self._prev_z = z
        if self._searching:
            radius = self.pitch_m * self._theta / (2.0 * math.pi)
            self._theta += 0.002 / max(radius, 0.002)  # about 2 mm of arc per step
            target_xy = est + radius * np.array([math.cos(self._theta), math.sin(self._theta)])
            dz = -0.001
        dxy = np.clip(target_xy - xy, -ACTION_LIMIT_M, ACTION_LIMIT_M)
        return np.array([dxy[0], dxy[1], dz], dtype=np.float32)
