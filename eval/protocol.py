"""Fixed evaluation protocol (docs/PROTOCOL.md §8).

Everything that defines *what* is measured lives here, so the rollout, the
runner, the summary and the recompute check cannot drift apart. Task geometry
and timing come from ``sim.constants`` (docs/PROTOCOL.md §10.2); the values the
protocol depends on are asserted against the specification at import time, so
an edited constant stops the evaluation instead of silently changing it.
"""
from __future__ import annotations

import re

from sim.constants import CONTROL_HZ, FORCE_LIMIT_N, MAX_STEPS, SUCCESS_DEPTH_M

PROTOCOL: str = "CONTRACTS v1"

# --- frozen values (docs/PROTOCOL.md §1) ----------------------------------------
assert CONTROL_HZ == 20, "docs/PROTOCOL.md §1: control rate is 20 Hz"
assert MAX_STEPS == 300, "docs/PROTOCOL.md §1: episode limit is 300 steps"
assert abs(SUCCESS_DEPTH_M - 0.015) < 1e-12, "docs/PROTOCOL.md §1: success depth is 15 mm"
assert abs(FORCE_LIMIT_N - 60.0) < 1e-12, "docs/PROTOCOL.md §1: force limit is 60 N"

# --- paired evaluation episodes (docs/PROTOCOL.md §8) ---------------------------
EVAL_SEED_BASE: int = 10_000
N_EVAL_EPISODES: int = 50
SIGMAS_MM: tuple[float, ...] = (2.0, 4.0)

# --- training grid being evaluated (docs/PROTOCOL.md §6) ------------------------
POLICIES: tuple[str, ...] = ("act", "diffusion")
OBS_MODES: tuple[str, ...] = ("touch", "notouch")
TRAIN_SEEDS: tuple[int, ...] = (0, 1, 2)
EXPERT_RUN: str = "expert"
RUN_NAME_RE = re.compile(r"^(act|diffusion)_(touch|notouch)_s(\d+)$")

# --- failure-mode rules (see eval/metrics.py) -------------------------------
FAILURE_MODES: tuple[str, ...] = (
    "none", "no_contact", "stuck_on_surface", "jammed", "timeout_searching", "diverged",
)
STUCK_CONTACT_FRACTION: float = 0.60   # in contact for at least this share of the episode
STUCK_MAX_DEPTH_M: float = 0.001       # ... while inserted less than 1 mm
JAM_MIN_DEPTH_M: float = 0.001         # partly inserted: 1 mm <= depth < success depth
# Depth gate: depth counts only over the opening: final xy error <= half the hole side + clearance (11 mm)
from sim.constants import CLEARANCE_M as _CLEARANCE_M, HOLE_SIDE_M as _HOLE_SIDE_M  # noqa: E402

OVER_OPENING_RADIUS_M: float = _HOLE_SIDE_M / 2.0 + _CLEARANCE_M
DIVERGE_RADIUS_M: float = 0.080        # horizontal distance from the hole estimate
# A control step counts as "in contact" when the gravity-compensated wrist
# force magnitude in the observation exceeds this value.
CONTACT_FORCE_THRESHOLD_N: float = 1.0
# docs/PROTOCOL.md §10.24: sustained force = rolling median of the unclipped wrist-force magnitude over
# this many control steps (0.25 s at 20 Hz); its episode maximum is compared with FORCE_LIMIT_N.
SUSTAINED_FORCE_WINDOW_STEPS: int = 5

# --- statistics (docs/PROTOCOL.md §8) -------------------------------------------
BOOTSTRAP_RESAMPLES: int = 10_000
BOOTSTRAP_SEED: int = 0


def eval_seeds(n_episodes: int = N_EVAL_EPISODES) -> list[int]:
    """The paired evaluation seeds: ``10_000 + i`` for ``i`` in ``0..n_episodes-1``."""
    return [EVAL_SEED_BASE + i for i in range(int(n_episodes))]


def sigma_value(sigma_mm: float) -> int | float:
    """Return sigma as an ``int`` when it is whole (2.0 -> 2), else as a float."""
    s = float(sigma_mm)
    return int(s) if s.is_integer() else s


def sigma_tag(sigma_mm: float) -> str:
    """File-name tag for a noise level: 2.0 -> ``"2"``, 2.5 -> ``"2.5"``."""
    return str(sigma_value(sigma_mm))


def result_filename(run: str, sigma_mm: float) -> str:
    """``{run}_sigma{σ}.jsonl`` (docs/PROTOCOL.md §8)."""
    return f"{run}_sigma{sigma_tag(sigma_mm)}.jsonl"


def parse_run_name(run: str) -> tuple[str, str, int | None]:
    """Split a run name into (policy, obs, seed).

    ``act_touch_s0`` -> ``("act", "touch", 0)``. The scripted expert reference
    is ``("expert", "touch", None)``: it reads the touch observations and has
    no training seed.
    """
    if run == EXPERT_RUN:
        return ("expert", "touch", None)
    m = RUN_NAME_RE.match(run)
    if m is None:
        raise ValueError(f"not a run name of the form {{policy}}_{{obs}}_s{{seed}}: {run!r}")
    return (m.group(1), m.group(2), int(m.group(3)))
