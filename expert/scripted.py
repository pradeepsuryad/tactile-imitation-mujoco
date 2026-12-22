"""Observation-only scripted expert for the peg-insertion task (CONTRACTS.md §4).

The expert sees exactly what a learned policy sees: ``obs["state"]``,
``obs["hole_estimate"]``, ``obs["touch_taxels"]`` and ``obs["wrist_ft"]``. It
never receives the simulator, the ``info`` dict or the hole's true position.

Phases
------
APPROACH  move to ``approach_height_m`` above the *estimated* hole centre.
DESCEND   go down (fast, then slow near the surface) until touch reports contact.
SEARCH    Archimedean spiral around the estimate with a light, force-regulated
          downward push. Two touch behaviours act here:
          * touch bias: the wrist torque gives the centre of pressure under the
            peg (intrinsic contact sensing). When the peg rests on the rim of the
            hole, the centre of pressure lies on the side that is still supported,
            so the spiral centre is shifted away from it, towards the opening.
          * free-fall probe: when the vertical load disappears the peg is over the
            opening, so lateral motion pauses and the expert feels straight down.
          A drop of the end effector below the contact height ends the search.
INSERT    push down with a force cap and (optionally) lateral compliance.
HOLD      a few zero actions, then stop.

Actions are Cartesian displacements of the environment's integrated target
(CONTRACTS.md §10.4). The expert keeps its own copy of that integrated target
(``_ref``), built only from its own past actions, so lateral motion is planned
on the commanded path instead of on the lagging measured position.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import IntEnum

import numpy as np

from sim.constants import ACTION_LIMIT_M, HOLE_TOP_Z_M, PEG_BOTTOM_BELOW_EE_M

OBS_KEYS: tuple[str, ...] = ("state", "hole_estimate", "touch_taxels", "wrist_ft")
_NOISE_STREAM_KEY: int = 0x5EED     # separates the action-noise stream from any other use of the seed


class Phase(IntEnum):
    APPROACH = 0
    DESCEND = 1
    SEARCH = 2
    INSERT = 3
    HOLD = 4
    DONE = 5


@dataclass(frozen=True)
class ExpertParams:
    """All tunable numbers of the expert. Lengths in metres, forces in newtons."""

    # APPROACH
    approach_height_m: float = 0.030
    approach_step_m: float = ACTION_LIMIT_M
    approach_tol_m: float = 0.0005
    approach_trim_gain: float = 0.3
    approach_settle_max_steps: int = 12
    # DESCEND
    descend_fast_step_m: float = 0.002
    descend_slow_step_m: float = 0.0005
    descend_slow_zone_m: float = 0.010
    descend_touch_zone_m: float = 0.0015       # last stretch before the nominal surface height
    descend_touch_step_m: float = 0.0005
    descend_pass_depth_m: float = 0.002
    # Contact cue = wrist |Fz| only. The pad-imbalance cue (contact_taxel_*) is off: with the
    # dome3 pads the free-space imbalance swings by tens of newtons while the hand moves, far
    # above any touchdown signal, whereas free-space |Fz| stays below 0.4 N.
    contact_taxel_cue: bool = False
    contact_taxel_delta_n: float = 0.3
    contact_taxel_steps: int = 2
    contact_fz_n: float = 3.0
    # Optional target back-off at touchdown. Off (0): a sudden unloading step destabilised
    # the simulated grasp in tuning, so the descent is slowed before contact instead.
    touchdown_keep_lead_m: float = 0.00025
    touchdown_max_unwind_m: float = 0.0
    # Both pads losing this much load at once means the peg has left the gripper.
    peg_lost_pad_drop_n: float = 30.0
    # SEARCH: spiral
    search_pitch_m: float = 0.0006
    search_step_m: float = 0.0004
    search_max_lateral_step_m: float = 0.0015
    # SEARCH: vertical force regulation (light push)
    search_push_step_m: float = 0.0003
    search_retract_step_m: float = 0.001
    search_force_target_n: float = 4.0
    search_force_gain_m_per_n: float = 0.00003
    search_force_free_n: float = 0.8
    search_probe_step_m: float = 0.0005
    surface_confirm_force_n: float = 2.0
    drop_threshold_m: float = 0.002
    # SEARCH: touch bias from the wrist torque (centre of pressure under the peg)
    touch_bias_enabled: bool = True
    bias_step_m: float = 0.0003
    search_step_biased_m: float = 0.0001
    bias_min_normal_n: float = 1.5
    bias_min_offset_m: float = 0.003
    bias_max_offset_m: float = 0.020
    bias_filter_alpha: float = 0.5
    bias_max_total_shift_m: float = 0.015
    # Wrist sensor calibration: base-frame wrench on the tool = sign * R @ observed wrench.
    # The environment already reports base-frame axes and "load applied to the gripper".
    ft_sensor_to_base: tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    ft_sign: float = 0.0          # 0 = resolve from the vertical force (see _wrench_on_tool)
    # Lever: the wrist sensor sits at the hand origin, 102.9 mm above ee_site (scene geometry).
    ft_lever_m: float = 0.1029 + PEG_BOTTOM_BELOW_EE_M
    # INSERT
    insert_step_m: float = 0.001
    insert_depth_m: float = 0.020
    insert_force_soft_n: float = 10.0
    insert_force_hard_n: float = 20.0
    insert_retract_step_m: float = 0.0003
    insert_compliance_m_per_n: float = 0.0
    insert_compliance_max_step_m: float = 0.0003
    insert_stall_steps: int = 10
    insert_stall_progress_m: float = 0.0003
    insert_wiggle_radius_m: float = 0.0003
    insert_popout_margin_m: float = 0.001
    # HOLD
    hold_steps: int = 5
    # Data-collection noise is applied in these phases only
    noise_phases: tuple[int, ...] = (int(Phase.APPROACH), int(Phase.DESCEND), int(Phase.SEARCH))

    def to_dict(self) -> dict:
        return asdict(self)


def spiral_offset(theta: float, pitch_m: float) -> np.ndarray:
    """Point of the Archimedean spiral r = pitch * theta / (2 pi), relative to its centre."""
    r = pitch_m * theta / (2.0 * np.pi)
    return np.array([r * np.cos(theta), r * np.sin(theta)])


def spiral_advance(theta: float, pitch_m: float, arc_step_m: float) -> float:
    """Advance the spiral angle by (about) ``arc_step_m`` of path length."""
    b = pitch_m / (2.0 * np.pi)
    r = b * theta
    return theta + arc_step_m / float(np.hypot(r, b))


def _wrench_on_tool(wrist_ft: np.ndarray, params: ExpertParams) -> tuple[np.ndarray, np.ndarray]:
    """Force and torque the environment applies to the tool, base-frame axes.

    With ``ft_sign = 0`` the sign is resolved from physics: a surface can only push the
    peg upwards, so the wrench is oriented to make its vertical force positive.
    """
    rot = np.asarray(params.ft_sensor_to_base, dtype=np.float64).reshape(3, 3)
    force = rot @ np.asarray(wrist_ft[:3], dtype=np.float64)
    torque = rot @ np.asarray(wrist_ft[3:6], dtype=np.float64)
    sign = params.ft_sign if params.ft_sign != 0.0 else (1.0 if force[2] >= 0.0 else -1.0)
    return sign * force, sign * torque


def pad_imbalance_n(touch_taxels: np.ndarray) -> float:
    """Half the difference between the summed left-pad and right-pad taxel forces.

    The two pads squeeze the peg with equal force unless an external load pushes the peg
    along the grip axis, so this is a touch measurement of that lateral load. Pad sums are
    used because single taxels swing by tens of newtons whenever the hand accelerates.
    """
    tax = np.asarray(touch_taxels, dtype=np.float64)
    half = tax.shape[0] // 2
    return 0.5 * float(tax[:half].sum() - tax[half:].sum())


def centre_of_pressure_xy(wrist_ft: np.ndarray, params: ExpertParams) -> np.ndarray | None:
    """Contact centre of pressure under the peg, relative to the peg axis (base-frame xy).

    For a contact force F = (fx, fy, n) applied at r = (px, py, -h) below the
    sensor, the measured torque is tau = r x F, which gives
    ``px = -(tau_y + h fx) / n`` and ``py = (tau_x - h fy) / n``.
    Returns ``None`` when the normal load is too small for a usable estimate.
    """
    force, torque = _wrench_on_tool(wrist_ft, params)
    normal = force[2]
    if normal < params.bias_min_normal_n:
        return None
    h = params.ft_lever_m
    px = -(torque[1] + h * force[0]) / normal
    py = (torque[0] - h * force[1]) / normal
    return np.array([px, py])


def lateral_force_base_xy(wrist_ft: np.ndarray, params: ExpertParams) -> np.ndarray:
    """Lateral force the environment applies to the tool, base-frame xy."""
    return _wrench_on_tool(wrist_ft, params)[0][:2]


def _limit_norm(vec: np.ndarray, max_norm: float) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= max_norm or norm == 0.0:
        return vec
    return vec * (max_norm / norm)


class ScriptedInsertionExpert:
    """Uses ONLY what the policy can see: obs['state'], obs['hole_estimate'],
    obs['touch_taxels'], obs['wrist_ft'] (CONTRACTS.md §4, constructor per §10.5)."""

    def __init__(self, seed: int, action_noise_mm: float = 0.0,
                 params: ExpertParams | None = None) -> None:
        self.seed = int(seed)
        self.action_noise_m = float(action_noise_mm) * 1e-3
        self.params = params if params is not None else ExpertParams()
        self.reset()

    # ------------------------------------------------------------------ API
    def reset(self) -> None:
        """Clear all episode state. The noise stream restarts from the constructor seed."""
        # Own stream: the environment seeds its scene generator with the same integer, and a
        # generator built from the bare seed would reproduce the scene's random draws.
        self._rng = np.random.default_rng(np.random.SeedSequence([self.seed, _NOISE_STREAM_KEY]))
        self.phase: Phase = Phase.APPROACH
        self.step_count: int = 0
        self.last_clean_action = np.zeros(3)
        self._ref: np.ndarray | None = None          # own copy of the integrated target
        self._prev_ee: np.ndarray | None = None
        self._trim = np.zeros(3)
        self._settle_steps = 0
        self._tax_base: float | None = None           # free-space pad imbalance
        self._taxel_hits = 0
        self._xy_hold = np.zeros(2)
        self._centre = np.zeros(2)
        self._centre_shift = np.zeros(2)
        self._theta = 0.0
        self._z_surface: float | None = None
        self._cop_filt: np.ndarray | None = None
        self._insert_best_z = np.inf
        self._insert_stall = 0
        self._wiggle_angle = 0.0
        self._hold_count = 0
        self._unwind = 0.0
        self.peg_lost = False
        self._quiet_step = False
        self.search_steps = 0
        self.bias_steps = 0
        self.probe_steps = 0

    def act(self, obs: dict) -> np.ndarray:
        ee = np.asarray(obs["state"], dtype=np.float64)[:3]
        est = np.asarray(obs["hole_estimate"], dtype=np.float64)[:2]
        tax = np.asarray(obs["touch_taxels"], dtype=np.float64)
        ft = np.asarray(obs["wrist_ft"], dtype=np.float64)
        if self._ref is None:
            self._ref = ee.copy()
            self._prev_ee = ee.copy()
        self.step_count += 1

        half = tax.shape[0] // 2
        if max(tax[:half].sum(), tax[half:].sum()) < -self.params.peg_lost_pad_drop_n:
            self.peg_lost = True                   # nothing left to insert: stop moving
            self.phase = Phase.DONE

        phase_at_start = self.phase
        self._quiet_step = False
        clean = self._dispatch(ee, est, tax, ft)
        clean = np.clip(clean, -ACTION_LIMIT_M, ACTION_LIMIT_M)
        self.last_clean_action = clean.copy()

        action = clean
        if self.action_noise_m > 0.0 and not self._quiet_step \
                and int(phase_at_start) in self.params.noise_phases \
                and int(self.phase) in self.params.noise_phases:
            action = clean + self._rng.normal(0.0, self.action_noise_m, size=3)
            action = np.clip(action, -ACTION_LIMIT_M, ACTION_LIMIT_M)

        self._ref = self._ref + action
        self._prev_ee = ee.copy()
        return action.astype(np.float32)

    # -------------------------------------------------------------- phases
    def _dispatch(self, ee: np.ndarray, est: np.ndarray, tax: np.ndarray, ft: np.ndarray) -> np.ndarray:
        # A phase handler may hand over to the next phase within the same step.
        for _ in range(4):
            if self.phase == Phase.APPROACH:
                out = self._approach(ee, est, tax)
            elif self.phase == Phase.DESCEND:
                out = self._descend(ee, tax, ft)
            elif self.phase == Phase.SEARCH:
                out = self._search(ee, ft)
            elif self.phase == Phase.INSERT:
                out = self._insert(ee, ft)
            elif self.phase == Phase.HOLD:
                out = self._hold()
            else:
                out = np.zeros(3)
            if out is not None:
                return out
        return np.zeros(3)

    def _approach(self, ee: np.ndarray, est: np.ndarray, tax: np.ndarray) -> np.ndarray | None:
        p = self.params
        # Taxel baseline: grip preload while the peg is in free space.
        imbalance = pad_imbalance_n(tax)
        self._tax_base = imbalance if self._tax_base is None else 0.7 * self._tax_base + 0.3 * imbalance
        goal = np.array([est[0], est[1], HOLE_TOP_Z_M + PEG_BOTTOM_BELOW_EE_M + p.approach_height_m])
        to_goal = goal + self._trim - self._ref
        if ee[2] < goal[2] - 0.005:
            to_goal[:2] = 0.0                      # too low to translate safely: rise first
        slack = 3.0 * self.action_noise_m          # data-collection noise keeps the target jittering
        if float(np.linalg.norm(to_goal)) > 1e-6 + slack:
            self._settle_steps = 0
            return _limit_norm(to_goal, p.approach_step_m)
        # The commanded target is at the goal: wait for the arm, then trim any steady offset.
        err = goal - ee
        speed = float(np.linalg.norm(ee - self._prev_ee))
        self._settle_steps += 1
        settled = speed < 0.0003 + slack
        close = (float(np.linalg.norm(err[:2])) < p.approach_tol_m + slack
                 and abs(err[2]) < 2.0 * p.approach_tol_m + slack)
        if (settled and close) or self._settle_steps > p.approach_settle_max_steps:
            self._xy_hold = (goal + self._trim)[:2]
            self.phase = Phase.DESCEND
            return None
        if settled:
            self._trim = self._trim + p.approach_trim_gain * err
        return to_goal

    def _descend(self, ee: np.ndarray, tax: np.ndarray, ft: np.ndarray) -> np.ndarray | None:
        p = self.params
        height = ee[2] - PEG_BOTTOM_BELOW_EE_M - HOLE_TOP_Z_M      # nominal peg bottom above the surface
        # Contact cue: wrist |Fz|, plus (optional, off by default) a debounced pad-imbalance cue.
        taxel_cue = False
        if p.contact_taxel_cue:
            taxel_change = abs(pad_imbalance_n(tax) - (self._tax_base or 0.0))
            self._taxel_hits = self._taxel_hits + 1 if taxel_change > p.contact_taxel_delta_n else 0
            taxel_cue = self._taxel_hits >= p.contact_taxel_steps
        if taxel_cue or abs(ft[2]) > p.contact_fz_n:
            self._centre = self._ref[:2].copy()
            self._centre_shift = np.zeros(2)
            self._theta = 0.0
            # The commanded target runs ahead of the arm during the descent. Take that lead
            # back out at touchdown so the stiff arm does not press hard on the surface.
            lead = float(ee[2] - self._ref[2])
            self._unwind = float(np.clip(lead - p.touchdown_keep_lead_m, 0.0, p.touchdown_max_unwind_m))
            self.phase = Phase.SEARCH
            return None
        if height < -p.descend_pass_depth_m:        # went past the top without touching: already in the hole
            self._z_surface = HOLE_TOP_Z_M + PEG_BOTTOM_BELOW_EE_M
            self._centre = self._ref[:2].copy()     # a later fall-back to SEARCH spirals from here
            self._centre_shift = np.zeros(2)
            self._theta = 0.0
            self._begin_insert(ee)
            return None
        if height > p.descend_slow_zone_m:
            dz = -p.descend_fast_step_m
        elif height > p.descend_touch_zone_m:
            dz = -p.descend_slow_step_m
        else:
            dz = -p.descend_touch_step_m
        xy = self._xy_hold - self._ref[:2]
        return np.array([xy[0], xy[1], dz])

    def _search(self, ee: np.ndarray, ft: np.ndarray) -> np.ndarray | None:
        p = self.params
        self.search_steps += 1
        load = abs(ft[2])

        # Track the height at which the peg is supported by the surface.
        if load > p.surface_confirm_force_n:
            if self._z_surface is None:
                self._z_surface = float(ee[2])
            elif abs(ee[2] - self._z_surface) < 0.0005:
                self._z_surface = 0.9 * self._z_surface + 0.1 * float(ee[2])

        if self._z_surface is not None and ee[2] < self._z_surface - p.drop_threshold_m:
            self._begin_insert(ee)
            return None

        if self._unwind > 0.0:                     # touchdown: back the target off, no lateral motion yet
            dz, self._unwind = self._unwind, 0.0
            self._quiet_step = True
            return np.array([0.0, 0.0, dz])

        if load < p.search_force_free_n:
            # Nothing under the peg: pause the spiral and feel straight down.
            self.probe_steps += 1
            self._quiet_step = True               # no collection noise while the peg is entering
            return np.array([0.0, 0.0, -p.search_probe_step_m])

        # Touch bias: shift the spiral centre away from the supported side.
        cop = centre_of_pressure_xy(ft, p) if p.touch_bias_enabled else None
        arc_step = p.search_step_m
        if cop is not None:
            a = p.bias_filter_alpha
            self._cop_filt = cop if self._cop_filt is None else (1.0 - a) * self._cop_filt + a * cop
            mag = float(np.linalg.norm(self._cop_filt))
            if p.bias_min_offset_m < mag < p.bias_max_offset_m:
                shift = self._centre_shift - p.bias_step_m * self._cop_filt / mag
                self._centre_shift = _limit_norm(shift, p.bias_max_total_shift_m)
                self.bias_steps += 1
                # While touch gives a direction the spiral only adds a slow dither, so the
                # bias (not the orbit) decides where the peg goes.
                arc_step = p.search_step_biased_m

        self._theta = spiral_advance(self._theta, p.search_pitch_m, arc_step)
        want = self._centre + self._centre_shift + spiral_offset(self._theta, p.search_pitch_m)
        xy = _limit_norm(want - self._ref[:2], p.search_max_lateral_step_m)

        dz = p.search_force_gain_m_per_n * (load - p.search_force_target_n)   # + = retract
        dz = float(np.clip(dz, -p.search_push_step_m, p.search_retract_step_m))
        return np.array([xy[0], xy[1], dz])

    def _begin_insert(self, ee: np.ndarray) -> None:
        self._xy_hold = self._ref[:2].copy()
        self._insert_best_z = float(ee[2])
        self._insert_stall = 0
        self.phase = Phase.INSERT

    def _insert(self, ee: np.ndarray, ft: np.ndarray) -> np.ndarray | None:
        p = self.params
        z_surface = self._z_surface if self._z_surface is not None else HOLE_TOP_Z_M + PEG_BOTTOM_BELOW_EE_M
        if ee[2] <= z_surface - p.insert_depth_m:
            self._hold_count = 0
            self.phase = Phase.HOLD
            return None

        # Progress / stall bookkeeping.
        if ee[2] < self._insert_best_z - p.insert_stall_progress_m:
            self._insert_best_z = float(ee[2])
            self._insert_stall = 0
        else:
            self._insert_stall += 1

        load = abs(ft[2])
        target_xy = self._xy_hold.copy()
        if self._insert_stall >= p.insert_stall_steps:
            if ee[2] > z_surface - p.insert_popout_margin_m:
                # The peg is back on the surface: resume the search where it stopped.
                self.phase = Phase.SEARCH
                return None
            # Jammed part-way: small circular wiggle around the insertion point.
            self._wiggle_angle += 0.9
            target_xy = target_xy + p.insert_wiggle_radius_m * np.array(
                [np.cos(self._wiggle_angle), np.sin(self._wiggle_angle)])

        xy = target_xy - self._ref[:2]
        if p.insert_compliance_m_per_n > 0.0:
            comply = _limit_norm(p.insert_compliance_m_per_n * lateral_force_base_xy(ft, p),
                                 p.insert_compliance_max_step_m)
            self._xy_hold = self._xy_hold + comply
            xy = xy + comply

        if load < p.insert_force_soft_n:
            dz = -p.insert_step_m
        elif load < p.insert_force_hard_n:
            dz = 0.0
        else:
            dz = p.insert_retract_step_m
        return np.array([xy[0], xy[1], dz])

    def _hold(self) -> np.ndarray | None:
        self._hold_count += 1
        if self._hold_count > self.params.hold_steps:
            self.phase = Phase.DONE
        return np.zeros(3)
