"""TactileInsertionEnv: Panda peg-in-hole with finger-pad taxels and a wrist F/T sensor.

Implements CONTRACTS.md §2 (API, observation and info fields) on the scene
built in `sim/scene.py` (CONTRACTS.md §1).

Sensor conventions
------------------
* `touch_taxels` (18,): left pad 3x3 then right pad 3x3, row-major. Row 0 is
  proximal (towards the palm), row 2 distal (towards the fingertip); column 0
  is at hand -x, column 2 at hand +x. At the held orientation the fingers
  close along the base x axis (left pad on the +x side of the peg, right pad
  on the -x side), hand x points along base +y and hand z points down, so
  the pad normals are along base x and the columns run along base y. A
  cylinder on a flat pad touches along a line, so in the nominal grasp only
  the middle column of each pad carries load. Each value is the taxel's normal force
  in newtons **minus its free-space reading taken after the grasp settles at
  reset**. The pads squeeze the peg, so the raw reading is never zero; the
  tared value is the change caused by external contact (it can be negative
  when load moves from one taxel to another).
* `wrist_ft` (6,): force (N) then torque (N m) measured at the hand site,
  expressed in base-frame axes, minus the free-space reading at reset.
  Sign: the external load applied *to* the gripper, so pressing the peg down
  on a surface gives a positive fz.
* Both are averaged over the 25 physics substeps of one control step (a
  20 Hz boxcar filter).
* Saturation (CONTRACTS.md §10.16): in the observation every taxel is clipped
  to +/- TAXEL_RANGE_N, every wrist force component to +/- WRIST_FORCE_RANGE_N
  and every wrist torque component to +/- WRIST_TORQUE_RANGE_NM. No physical
  load in this task comes near these limits; simulator contact transients can.
  `info["peak_wrist_force_n"]` and `info["force_violation"]` use the
  *unclipped* filtered force magnitude (equal to `norm(obs["wrist_ft"][:3])`
  whenever no force component is saturated). `info["peak_wrist_force_raw_n"]`
  is the running maximum of the unfiltered, unclipped 500 Hz magnitude (it
  includes inertial transients of the hand and is always at least as large).
  The force limit of the controller (CONTRACTS.md §10.4) also uses the
  unclipped magnitude; clipping at 150 N cannot change a 40 N threshold test.
* `info["contact_made"]` is simulator ground truth: it latches when the peg,
  the hand or a finger (including the pad elements) touches the fixture or
  the table at any physics substep.
* `info["peg_dropped"]` latches when the peg has moved more than 15 mm from
  its place in the hand. From then on `info["insertion_depth_m"]` is frozen
  at its value at that step, and `info["success"]` cannot become true.

`info["true_hole_xy"]` is ground truth for evaluation and tests only. It is
never part of an observation.

Episode start
-------------
The peg is grasped by friction once per env instance (the gripper closes on it
and the grasp relaxes for GRASP_SETTLE_TIME_S); every `reset()` restores that
state, moves the fixture to the newly sampled hole position, and settles a
further SETTLE_TIME_S before taking the sensor baselines. The end effector
starts above the *nominal* hole position with the peg's bottom face 30 mm
above the fixture's top surface.

Motion
------
`step()` casts the action to float32, clips it to +/- ACTION_LIMIT_M and
integrates it into a Cartesian target, which is kept inside a box of
+/- 0.10 m in x and y around the nominal hole and
[HOLE_TOP_Z_M, EE_START_Z_M + 0.10] in z. While the wrist force magnitude is
above CONTROLLER_FORCE_LIMIT_N (CONTRACTS.md §10.4), a negative dz is not
integrated and the target z is raised to at most 1 mm below the current
end-effector z, so servo lag cannot wind the target up below a surface.
Joint targets from the Cartesian controller are ramped linearly over the 25
physics substeps.
"""
from __future__ import annotations

import mujoco
import numpy as np

from control.cartesian import CartesianController
from sim import constants as C
from sim import scene as S

# Sign that turns MuJoCo's force/torque sensor reading into "external load on the gripper".
_FT_SIGN: float = -1.0

# Integrated Cartesian target is kept inside this box (base frame, metres).
_TARGET_LO = np.array([C.HOLE_NOMINAL_XY[0] - 0.10, C.HOLE_NOMINAL_XY[1] - 0.10, C.HOLE_TOP_Z_M])
_TARGET_HI = np.array([C.HOLE_NOMINAL_XY[0] + 0.10, C.HOLE_NOMINAL_XY[1] + 0.10, C.EE_START_Z_M + 0.10])

_PEG_DROP_DISTANCE_M: float = 0.015

# Action clip in the action dtype (float32), and the force limiter's wind-up margin.
_ACTION_LIMIT_F32 = np.float32(C.ACTION_LIMIT_M)
_WINDUP_MARGIN_M: float = 0.001

# Symmetric saturation range of the six wrist channels (CONTRACTS.md §10.16).
_FT_RANGE = np.array([C.WRIST_FORCE_RANGE_N] * 3 + [C.WRIST_TORQUE_RANGE_NM] * 3)

# Geom classes for the contact flag: a contact between class 1 and class 2 counts.
_CLS_ENV: int = 1          # fixture walls and floor, table
_CLS_GRIPPER: int = 2      # peg, hand, fingers (including the pad elements)

# One-off grasp settle (per env instance); each reset() then settles SETTLE_TIME_S more.
GRASP_SETTLE_TIME_S: float = 4.0
_STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION


class TactileInsertionEnv:
    """See CONTRACTS.md §2."""

    def __init__(self, seed: int, noise_sigma_mm: float = 2.0, render: bool = False,
                 max_steps: int = C.MAX_STEPS, menagerie_root: str = "third_party/mujoco_menagerie"):
        self.noise_sigma_m = float(noise_sigma_mm) * 1e-3
        self.max_steps = int(max_steps)
        self._render_enabled = bool(render)
        self._rng = np.random.default_rng(seed)

        self.model = S.build_model(menagerie_root)
        self.data = mujoco.MjData(self.model)
        m = self.model

        def _id(kind: mujoco.mjtObj, name: str) -> int:
            i = mujoco.mj_name2id(m, kind, name)
            if i < 0:
                raise KeyError(name)
            return i

        self._ee_site = _id(mujoco.mjtObj.mjOBJ_SITE, S.EE_SITE)
        self._ft_site = _id(mujoco.mjtObj.mjOBJ_SITE, S.FT_SITE)
        self._hand_body = _id(mujoco.mjtObj.mjOBJ_BODY, "hand")
        self._peg_body = _id(mujoco.mjtObj.mjOBJ_BODY, S.PEG_BODY)
        self._peg_geom = _id(mujoco.mjtObj.mjOBJ_GEOM, S.PEG_GEOM)
        fixture_body = _id(mujoco.mjtObj.mjOBJ_BODY, S.FIXTURE_BODY)
        self._fixture_mocap = int(m.body_mocapid[fixture_body])
        env_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == fixture_body]
        env_geoms.append(_id(mujoco.mjtObj.mjOBJ_GEOM, "table"))

        def _in_gripper(b: int) -> bool:          # the peg, or the hand or any body below it
            while b > 0:
                if b in (self._hand_body, self._peg_body):
                    return True
                b = int(m.body_parentid[b])
            return False

        self._contact_class = np.zeros(m.ngeom, dtype=np.int8)
        for g in range(m.ngeom):
            if _in_gripper(int(m.geom_bodyid[g])):
                self._contact_class[g] = _CLS_GRIPPER
        self._contact_class[env_geoms] = _CLS_ENV

        arm_j = [_id(mujoco.mjtObj.mjOBJ_JOINT, n) for n in S.ARM_JOINTS]
        fin_j = [_id(mujoco.mjtObj.mjOBJ_JOINT, n) for n in S.FINGER_JOINTS]
        self._arm_qadr = np.array([m.jnt_qposadr[j] for j in arm_j])
        self._arm_dadr = np.array([m.jnt_dofadr[j] for j in arm_j])
        self._fin_qadr = np.array([m.jnt_qposadr[j] for j in fin_j])
        peg_j = _id(mujoco.mjtObj.mjOBJ_JOINT, "peg_free")
        self._peg_qadr = int(m.jnt_qposadr[peg_j])

        touch_adr = [int(m.sensor_adr[_id(mujoco.mjtObj.mjOBJ_SENSOR, f"touch_{t}_{i}")])
                     for t in ("L", "R") for i in range(C.N_TAXELS_PER_PAD)]
        self._touch_adr = np.array(touch_adr)
        self._f_adr = int(m.sensor_adr[_id(mujoco.mjtObj.mjOBJ_SENSOR, "wrist_force")])
        self._t_adr = int(m.sensor_adr[_id(mujoco.mjtObj.mjOBJ_SENSOR, "wrist_torque")])

        # Start pose: hand pointing straight down above the nominal hole position.
        scratch = mujoco.MjData(m)
        scratch.qpos[self._arm_qadr] = S.HOME_ARM_QPOS
        mujoco.mj_kinematics(m, scratch)
        self._target_quat = np.zeros(4)
        mujoco.mju_mat2Quat(self._target_quat, scratch.site_xmat[self._ee_site])
        self._start_pos = np.array([C.HOLE_NOMINAL_XY[0], C.HOLE_NOMINAL_XY[1], C.EE_START_Z_M])
        self._q_start = S.solve_arm_ik(m, scratch, self._ee_site, self._arm_qadr, self._arm_dadr,
                                       S.HOME_ARM_QPOS, self._start_pos, self._target_quat)

        self._controller: CartesianController | None = None
        self._renderer = None
        self._target = self._start_pos.copy()
        self._ft_baseline = np.zeros(6)
        self._touch_baseline = np.zeros(C.N_TAXELS)
        self._ft_filtered = np.zeros(6)
        self._touch_filtered = np.zeros(C.N_TAXELS)
        self._true_hole_xy = np.array(C.HOLE_NOMINAL_XY, dtype=float)
        self._hole_estimate = self._true_hole_xy.copy()
        self._peg_in_hand0 = np.zeros(3)
        self._steps = 0
        self._peak_force = 0.0
        self._peak_force_raw = 0.0
        self._arm_act = np.arange(7)
        self._grasp_state: np.ndarray | None = None
        self._force_violation = False
        self._contact_made = False
        self._success = False
        self._dropped = False
        self._depth_at_drop: float | None = None
        self._needs_reset = True
        self.last_info: dict = {}

    # ------------------------------------------------------------------ sensors
    def _read_ft(self) -> np.ndarray:
        """Raw wrist force/torque in base-frame axes (not tared)."""
        d = self.data
        rot = d.site_xmat[self._ft_site].reshape(3, 3)
        out = np.empty(6)
        out[:3] = rot @ d.sensordata[self._f_adr:self._f_adr + 3]
        out[3:] = rot @ d.sensordata[self._t_adr:self._t_adr + 3]
        return _FT_SIGN * out

    def _read_touch(self) -> np.ndarray:
        return self.data.sensordata[self._touch_adr]

    def _peg_bottom(self) -> np.ndarray:
        d = self.data
        axis = d.xmat[self._peg_body].reshape(3, 3)[:, 2]
        return d.xpos[self._peg_body] - axis * (C.PEG_LENGTH_M / 2.0)

    def _peg_in_hand(self) -> np.ndarray:
        d = self.data
        rot = d.xmat[self._hand_body].reshape(3, 3)
        return rot.T @ (d.xpos[self._peg_body] - d.xpos[self._hand_body])

    def _gripper_touching_environment(self) -> bool:
        """True if a current contact joins the peg, hand or a finger to the fixture or the table."""
        d = self.data
        n = d.ncon
        if n == 0:
            return False
        c = self._contact_class[d.contact.geom[:n]]
        return bool(np.any((c[:, 0] | c[:, 1]) == (_CLS_ENV | _CLS_GRIPPER)))

    # ---------------------------------------------------------------------- API
    def reset(self, seed: int | None = None) -> dict:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        m, d = self.model, self.data
        if self._grasp_state is None:
            self._grasp_state = self._make_grasp_state()

        # Restore the grasped start state (identical for every episode).
        mujoco.mj_resetData(m, d)
        mujoco.mj_setState(m, d, self._grasp_state, _STATE_SPEC)
        d.time = 0.0

        # Episode randomisation (fixed draw order: hole x, y, then estimate noise x, y).
        nominal = np.array(C.HOLE_NOMINAL_XY, dtype=float)
        self._true_hole_xy = nominal + self._rng.uniform(-C.HOLE_XY_RANGE_M, C.HOLE_XY_RANGE_M, size=2)
        self._hole_estimate = self._true_hole_xy + self._rng.normal(0.0, 1.0, size=2) * self.noise_sigma_m
        d.mocap_pos[self._fixture_mocap] = [self._true_hole_xy[0], self._true_hole_xy[1], 0.0]

        # Settle for SETTLE_TIME_S with the Cartesian controller holding the start
        # pose. The free-space sensor baselines are the mean over the last control period.
        self._target = self._start_pos.copy()
        self._controller = CartesianController(m, d, S.EE_SITE, list(S.ARM_JOINTS))
        self._arm_act = np.asarray(getattr(self._controller, "actuator_ids", np.arange(7)), dtype=int)
        n_periods = int(round(C.SETTLE_TIME_S * C.CONTROL_HZ))
        ft_acc = np.zeros(6)
        touch_acc = np.zeros(C.N_TAXELS)
        for _ in range(n_periods):
            ft_acc, touch_acc, _ = self._advance(self._controller.command(self._target, self._target_quat))
        self._ft_baseline = ft_acc / C.PHYSICS_SUBSTEPS
        self._touch_baseline = touch_acc / C.PHYSICS_SUBSTEPS
        self._ft_filtered = np.zeros(6)
        self._touch_filtered = np.zeros(C.N_TAXELS)

        self._peg_in_hand0 = self._peg_in_hand().copy()
        self._steps = 0
        self._peak_force = 0.0
        self._peak_force_raw = 0.0
        self._force_violation = False
        self._contact_made = False
        self._success = False
        self._dropped = False
        self._depth_at_drop = None
        self._needs_reset = False
        self.last_info = self._info()
        return self._obs()

    def step(self, action: np.ndarray) -> tuple[dict, float, bool, bool, dict]:
        if self._needs_reset:
            raise RuntimeError("call reset() before step()")
        m, d = self.model, self.data
        # Actions are float32 (CONTRACTS.md §2): cast first, then clip in float32, so an
        # oversized action and a pre-clipped float32 action give bit-identical targets.
        a32 = np.nan_to_num(np.asarray(action, dtype=np.float32).reshape(3), nan=0.0, posinf=0.0, neginf=0.0)
        a = np.clip(a32, -_ACTION_LIMIT_F32, _ACTION_LIMIT_F32).astype(np.float64)

        # CONTRACTS.md §10.4: no further downward target motion while over the force limit,
        # and no wind-up: the target z is raised to at most _WINDUP_MARGIN_M below the
        # current end-effector z (servo lag would otherwise leave it far below a surface).
        force_mag = float(np.linalg.norm(self._ft_filtered[:3]))
        over_limit = force_mag > C.CONTROLLER_FORCE_LIMIT_N
        if over_limit and a[2] < 0.0:
            a[2] = 0.0
        self._target = np.clip(self._target + a, _TARGET_LO, _TARGET_HI)
        if over_limit:
            floor_z = float(d.site_xpos[self._ee_site][2]) - _WINDUP_MARGIN_M
            self._target[2] = min(max(self._target[2], floor_z), _TARGET_HI[2])

        q_cmd = self._controller.command_with_force_limit(
            self._target, self._target_quat, force_mag, limit_n=C.CONTROLLER_FORCE_LIMIT_N)
        d.ctrl[7] = 0.0                                   # gripper stays closed
        ft_acc, touch_acc, raw_peak = self._advance(q_cmd, track_contact=True)
        # Unclipped filtered signals; the observation clips them (see _obs).
        self._ft_filtered = ft_acc / C.PHYSICS_SUBSTEPS - self._ft_baseline
        self._touch_filtered = touch_acc / C.PHYSICS_SUBSTEPS - self._touch_baseline
        self._peak_force_raw = max(self._peak_force_raw, raw_peak)
        self._peak_force = max(self._peak_force, float(np.linalg.norm(self._ft_filtered[:3])))
        if self._peak_force > C.FORCE_LIMIT_N:
            self._force_violation = True
        if not self._dropped:
            slip = float(np.linalg.norm(self._peg_in_hand() - self._peg_in_hand0))
            if slip > _PEG_DROP_DISTANCE_M:
                self._dropped = True
                self._depth_at_drop = float(C.HOLE_TOP_Z_M - self._peg_bottom()[2])

        self._steps += 1
        info = self._info()
        self._success = self._success or info["success"]
        info["success"] = self._success
        terminated = bool(self._success)
        truncated = bool(self._steps >= self.max_steps)
        self.last_info = info
        return self._obs(), (1.0 if terminated else 0.0), terminated, truncated, info

    def render_frame(self) -> np.ndarray | None:
        if not self._render_enabled:
            return None
        if self._renderer is None:
            from sim.render import FrameRenderer
            self._renderer = FrameRenderer(self.model)
        return self._renderer.render(self.data)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # ------------------------------------------------------------------ helpers
    def _make_grasp_state(self) -> np.ndarray:
        """Grasp the peg once and return the settled physics state.

        The arm is put at the start pose with the peg between the open pads, the
        gripper closes, and the simulation runs for GRASP_SETTLE_TIME_S with the
        Cartesian controller holding the pose. Closing leaves a small internal
        moment in the grasp that relaxes with a time constant of about 0.6 s; a
        long settle here lets every episode start from a relaxed grasp, so the
        tared taxels stay near zero in free space. The result does not depend on
        the hole position (the peg starts 30 mm above the fixture).
        """
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[self._arm_qadr] = self._q_start
        d.qpos[self._fin_qadr] = C.PEG_RADIUS_M + 0.0003
        d.ctrl[:7] = self._q_start
        d.ctrl[7] = 0.0                                   # close and hold
        mujoco.mj_forward(m, d)
        ee = d.site_xpos[self._ee_site]
        peg_centre = ee + np.array([0.0, 0.0, C.PEG_LENGTH_M / 2.0 - C.PEG_BOTTOM_BELOW_EE_M])
        d.qpos[self._peg_qadr:self._peg_qadr + 3] = peg_centre
        d.qpos[self._peg_qadr + 3:self._peg_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        controller = CartesianController(m, d, S.EE_SITE, list(S.ARM_JOINTS))
        self._arm_act = np.asarray(getattr(controller, "actuator_ids", np.arange(7)), dtype=int)
        for _ in range(int(round(GRASP_SETTLE_TIME_S * C.CONTROL_HZ))):
            self._advance(controller.command(self._start_pos, self._target_quat))
        state = np.empty(mujoco.mj_stateSize(m, _STATE_SPEC))
        mujoco.mj_getState(m, d, state, _STATE_SPEC)
        return state

    def _advance(self, q_cmd: np.ndarray, track_contact: bool = False) -> tuple[np.ndarray, np.ndarray, float]:
        """Run one control period. The arm's joint targets are ramped linearly from the
        previous command to `q_cmd` over the substeps (as a joint motion generator would),
        which avoids a 20 Hz step change at the position servos.

        With `track_contact`, the contacts of every substep are checked and
        `_contact_made` latches on the first peg/hand/finger contact with the
        fixture or the table.

        Returns the summed raw wrist F/T, the summed raw taxel forces, and the largest
        unfiltered tared force magnitude seen in the period.
        """
        m, d = self.model, self.data
        q_new = np.asarray(q_cmd, dtype=float).reshape(-1)[: self._arm_act.size]
        q_old = d.ctrl[self._arm_act].copy()
        ft_acc = np.zeros(6)
        touch_acc = np.zeros(C.N_TAXELS)
        raw_peak = 0.0
        n = C.PHYSICS_SUBSTEPS
        base_f = self._ft_baseline[:3]
        check = track_contact and not self._contact_made
        for k in range(n):
            d.ctrl[self._arm_act] = q_old + (q_new - q_old) * ((k + 1) / n)
            mujoco.mj_step(m, d)
            if check and self._gripper_touching_environment():
                self._contact_made = True
                check = False
            ft = self._read_ft()
            ft_acc += ft
            touch_acc += d.sensordata[self._touch_adr]
            f = ft[:3] - base_f
            mag = float(np.sqrt(f @ f))
            if mag > raw_peak:
                raw_peak = mag
        return ft_acc, touch_acc, raw_peak

    def _obs(self) -> dict:
        d = self.data
        state = np.empty(4, dtype=np.float32)
        state[:3] = d.site_xpos[self._ee_site]
        state[3] = d.qpos[self._fin_qadr].sum()
        # Saturation, CONTRACTS.md §10.16 (the info metrics use the unclipped values).
        touch = np.clip(self._touch_filtered, -C.TAXEL_RANGE_N, C.TAXEL_RANGE_N)
        ft = np.clip(self._ft_filtered, -_FT_RANGE, _FT_RANGE)
        return {
            "state": state,
            "hole_estimate": self._hole_estimate.astype(np.float32),
            "touch_taxels": touch.astype(np.float32),
            "wrist_ft": ft.astype(np.float32),
        }

    def _info(self) -> dict:
        bottom = self._peg_bottom()
        depth = float(C.HOLE_TOP_Z_M - bottom[2])
        if self._depth_at_drop is not None:             # frozen once the peg is dropped
            depth = self._depth_at_drop
        half = C.HOLE_SIDE_M / 2.0
        in_opening = bool(np.all(np.abs(bottom[:2] - self._true_hole_xy) <= half))
        slip = float(np.linalg.norm(self._peg_in_hand() - self._peg_in_hand0))
        return {
            "success": bool(depth >= C.SUCCESS_DEPTH_M and in_opening and not self._dropped),
            "insertion_depth_m": depth,
            "peak_wrist_force_n": float(self._peak_force),
            "force_violation": bool(self._force_violation),
            "contact_made": bool(self._contact_made),
            "true_hole_xy": self._true_hole_xy.copy(),
            # extras (not required by CONTRACTS.md §2)
            "peak_wrist_force_raw_n": float(self._peak_force_raw),
            "peg_slip_m": slip,
            "peg_dropped": bool(self._dropped),
            "steps": int(self._steps),
        }
