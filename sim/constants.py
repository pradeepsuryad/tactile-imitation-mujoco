"""Shared task constants (CONTRACTS.md §1 and §10.2).

These describe fixed task geometry and timing. The hole's true xy position is
re-sampled every episode and is deliberately *not* a constant.
"""
from __future__ import annotations

# --- timing ---------------------------------------------------------------
PHYSICS_DT_S: float = 0.002          # 500 Hz physics
CONTROL_HZ: int = 20                 # policy / controller rate
PHYSICS_SUBSTEPS: int = 25           # physics steps per env.step()
MAX_STEPS: int = 300                 # 15 s episode limit
SETTLE_TIME_S: float = 0.5           # settle after closing the gripper at reset

# --- action ---------------------------------------------------------------
ACTION_LIMIT_M: float = 0.005        # per-step Cartesian displacement clip

# --- peg ------------------------------------------------------------------
PEG_RADIUS_M: float = 0.010
PEG_LENGTH_M: float = 0.060
PEG_MASS_KG: float = 0.05

# --- hole fixture ---------------------------------------------------------
CLEARANCE_M: float = 0.0005                      # radial clearance
HOLE_SIDE_M: float = 2.0 * PEG_RADIUS_M + 2.0 * CLEARANCE_M   # square opening side
HOLE_DEPTH_M: float = 0.030
HOLE_NOMINAL_XY: tuple[float, float] = (0.50, 0.00)   # robot base frame
HOLE_XY_RANGE_M: float = 0.010                   # uniform +/- per axis
HOLE_TOP_Z_M: float = 0.100                      # z of the fixture's top surface, base frame

# --- success / safety -----------------------------------------------------
SUCCESS_DEPTH_M: float = 0.015
FORCE_LIMIT_N: float = 60.0                      # "force violation" threshold (logged)
CONTROLLER_FORCE_LIMIT_N: float = 40.0           # controller stops pushing down above this

# --- end effector / grasp -------------------------------------------------
# Nominal distance from the `ee_site` (between the finger pads) down to the
# peg's bottom face when the peg is grasped.
PEG_BOTTOM_BELOW_EE_M: float = 0.050
# Height of the peg's bottom face above the hole's top surface at reset.
START_CLEARANCE_M: float = 0.030
# End-effector start pose offset: the arm starts above the *nominal* hole xy.
EE_START_Z_M: float = HOLE_TOP_Z_M + START_CLEARANCE_M + PEG_BOTTOM_BELOW_EE_M

# --- sensors --------------------------------------------------------------
# Finger-pad shape. "flat": a flat 3 x 3 pad (a cylinder then touches only the
# middle column). "facet3": the two side columns are angled to be tangent to the
# peg, so all three columns of every pad carry load. "dome3": spherical bumps
# whose apexes are at the facet3 tangent points (one contact point per taxel).
# One-line switch.
PAD_LAYOUT: str = "dome3"
N_TAXELS_PER_PAD: int = 9            # 3 x 3 grid, row-major
N_TAXELS: int = 18                   # left pad then right pad
TAXEL_PITCH_M: float = 0.0055
CONTACT_TAXEL_THRESHOLD_N: float = 0.05
CONTACT_WRIST_THRESHOLD_N: float = 1.0

# Sensor saturation (CONTRACTS.md §10.16). The tared observation channels are
# clipped to +/- these values: every taxel, every wrist force component (base
# axes) and every wrist torque component. The `info` force metrics use the
# unclipped signal.
TAXEL_RANGE_N: float = 70.0          # clamping force of one finger
WRIST_FORCE_RANGE_N: float = 150.0
WRIST_TORQUE_RANGE_NM: float = 15.0
