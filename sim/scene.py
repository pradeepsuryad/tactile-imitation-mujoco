"""Scene construction for the tactile peg-in-hole task (CONTRACTS.md §1).

The Franka Panda is loaded unmodified from MuJoCo Menagerie and the task
objects (table, hole fixture, peg, finger-pad taxels, wrist force/torque
sensor, `ee_site`) are added programmatically with `mujoco.MjSpec`, so the
third-party model files are never edited.

`python -m sim.scene` exports the compiled scene to `sim/assets/scene.xml`
for inspection.
"""
from __future__ import annotations

import os

import mujoco
import numpy as np

from sim import constants as C

ARM_JOINTS: list[str] = [f"joint{i}" for i in range(1, 8)]
FINGER_JOINTS: list[str] = ["finger_joint1", "finger_joint2"]
EE_SITE: str = "ee_site"
FT_SITE: str = "ft_site"
PEG_BODY: str = "peg"
PEG_GEOM: str = "peg_geom"
FIXTURE_BODY: str = "fixture"

# Finger-pad geometry in the finger body frame (Menagerie panda.xml): the pad's
# inner surface is the plane y = 0 and the pad centre is 44.5 mm along z.
PAD_CENTRE_Z_M: float = 0.0445
FINGER_Z_IN_HAND_M: float = 0.0584
EE_Z_IN_HAND_M: float = FINGER_Z_IN_HAND_M + PAD_CENTRE_Z_M      # 0.1029

# Grip: constant squeeze force per finger once the position actuator saturates.
GRIP_FORCE_PER_FINGER_N: float = 70.0

# Contact parameters.
STIFF_SOLREF = (0.004, 1.0)                       # 2 x timestep, critically damped
STIFF_SOLIMP = (0.995, 0.9995, 0.0005, 0.5, 2.0)
PAD_FRICTION = (1.5, 0.05, 0.001)                 # pad-on-peg (pad has priority)
PEG_FRICTION = (0.3, 0.005, 0.0001)               # peg-on-fixture
DOME_RADIUS_M: float = 0.0026                     # "dome3" pad elements
FIXTURE_OUTER_HALF_M: float = 0.060
FIXTURE_FLOOR_THICKNESS_M: float = 0.010
TABLE_TOP_Z_M: float = C.HOLE_TOP_Z_M - C.HOLE_DEPTH_M - FIXTURE_FLOOR_THICKNESS_M

# Collision bits: bit 0 = robot (Menagerie default), bit 1 = task objects.
_ROBOT_BIT, _TASK_BIT = 1, 2

HOME_ARM_QPOS = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])


def taxel_local_positions(finger: str) -> np.ndarray:
    """(9, 3) taxel centres in the finger body frame, row-major.

    Row 0 is proximal (towards the palm), row 2 is distal (towards the
    fingertip). Column 0 is at hand -x, column 2 at hand +x, for both fingers
    (the right finger's frame is rotated 180 degrees about z, so its local x
    is mirrored here).
    """
    sign = 1.0 if finger == "left" else -1.0
    out = np.zeros((C.N_TAXELS_PER_PAD, 3))
    for r in range(3):
        for c in range(3):
            out[3 * r + c] = [sign * (c - 1) * C.TAXEL_PITCH_M, 0.0,
                              PAD_CENTRE_Z_M + (r - 1) * C.TAXEL_PITCH_M]
    return out


def pad_element_pose(taxel_pos: np.ndarray, half_thickness: float) -> tuple[list[float], list[float]]:
    """Position and quaternion (finger frame) of the pad contact element under one taxel.

    In the finger frame the pad's inner plane is y = 0 and the grasped peg's axis
    is the line x = 0, y = -PEG_RADIUS_M. "flat": every element's inner face lies
    in the plane y = 0. "facet3": the side-column elements (x = +/- pitch) are
    rotated about z so their inner face is tangent to the peg surface at the same
    x, which makes the pad a three-facet jaw that touches the peg on all columns.
    """
    x, z = float(taxel_pos[0]), float(taxel_pos[2])
    if C.PAD_LAYOUT not in ("flat", "facet3", "dome3"):
        raise ValueError(f"unknown PAD_LAYOUT {C.PAD_LAYOUT!r}")
    if C.PAD_LAYOUT == "flat" or abs(x) < 1e-9:
        return [x, half_thickness, z], [1.0, 0.0, 0.0, 0.0]
    r = C.PEG_RADIUS_M
    theta = float(np.arcsin(x / r))                       # signed tangent angle
    face = np.array([x, -r * (1.0 - np.cos(theta))])       # tangent point on the peg surface
    outward = np.array([np.sin(theta), np.cos(theta)])     # from the peg axis towards the pad
    centre = face + half_thickness * outward
    phi = -theta                                           # rotation about finger z
    return [float(centre[0]), float(centre[1]), z], [float(np.cos(phi / 2.0)), 0.0, 0.0, float(np.sin(phi / 2.0))]


def _panda_xml(menagerie_root: str) -> str:
    path = os.path.join(menagerie_root, "franka_emika_panda", "panda.xml")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Panda model not found at {path}")
    return path


def build_spec(menagerie_root: str = "third_party/mujoco_menagerie") -> mujoco.MjSpec:
    """Return the uncompiled scene spec."""
    spec = mujoco.MjSpec.from_file(_panda_xml(menagerie_root))
    spec.modelname = "tactile_insertion"

    # --- options -----------------------------------------------------------
    spec.option.timestep = C.PHYSICS_DT_S
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 20.0

    # The home keyframe no longer matches nq once the peg's free joint exists.
    for key in list(spec.keys):
        spec.delete(key)

    # --- robot: gravity compensation, as on the real arm ---------------------
    for body in spec.bodies:
        if body.name.startswith("link") or body.name in ("hand", "left_finger", "right_finger"):
            body.gravcomp = 1.0
        # The arm links stay far from the table inside the task workspace (the env
        # clamps the Cartesian target), so their mesh collisions are switched off for
        # speed. The hand and fingers keep theirs.
        if body.name.startswith("link"):
            for geom in body.geoms:
                geom.contype = 0
                geom.conaffinity = 0

    # --- gripper actuator: stiff position servo that saturates at the grip force
    grip = spec.actuator("actuator8")
    kp, kv = 20000.0, 100.0
    gain = np.zeros(10)
    gain[0] = kp * 0.04 / 255.0
    bias = np.zeros(10)
    bias[1], bias[2] = -kp, -kv
    grip.gainprm = gain
    grip.biasprm = bias
    grip.forcerange = [-2.0 * GRIP_FORCE_PER_FINGER_N, 2.0 * GRIP_FORCE_PER_FINGER_N]

    # --- hand: end-effector site and wrist force/torque site -----------------
    hand = spec.body("hand")
    hand.add_site(name=EE_SITE, pos=[0.0, 0.0, EE_Z_IN_HAND_M], size=[0.002, 0.002, 0.002],
                  type=mujoco.mjtGeom.mjGEOM_SPHERE, rgba=[1.0, 0.2, 0.2, 1.0], group=4)
    hand.add_site(name=FT_SITE, pos=[0.0, 0.0, 0.0], size=[0.004, 0.004, 0.004],
                  type=mujoco.mjtGeom.mjGEOM_SPHERE, rgba=[0.2, 0.2, 1.0, 1.0], group=4)

    # --- finger pads: 3 x 3 contact elements, each inside one taxel site -------
    elem_half = [0.0026, 0.0010, 0.0026]
    site_half = [C.TAXEL_PITCH_M / 2.0, 0.0030, C.TAXEL_PITCH_M / 2.0]
    for finger, tag in (("left", "L"), ("right", "R")):
        body = spec.body(f"{finger}_finger")
        for i, p in enumerate(taxel_local_positions(finger)):
            if C.PAD_LAYOUT == "dome3":
                # Spherical bump whose apex sits at the facet's tangent point: one
                # contact point per taxel (a box facet gives two and is ~3x slower).
                elem_type, elem_size = mujoco.mjtGeom.mjGEOM_SPHERE, [DOME_RADIUS_M, 0.0, 0.0]
                elem_pos, elem_quat = pad_element_pose(p, DOME_RADIUS_M)
            else:
                elem_type, elem_size = mujoco.mjtGeom.mjGEOM_BOX, elem_half
                elem_pos, elem_quat = pad_element_pose(p, elem_half[1])
            body.add_geom(
                name=f"pad_{tag}_{i}", type=elem_type, size=elem_size,
                pos=elem_pos, quat=elem_quat, mass=0.0,
                contype=_TASK_BIT, conaffinity=_TASK_BIT, priority=1, condim=4,
                friction=list(PAD_FRICTION), solref=list(STIFF_SOLREF), solimp=list(STIFF_SOLIMP),
                rgba=[0.1, 0.6, 0.3, 1.0], group=2)
            body.add_site(
                name=f"taxel_{tag}_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=site_half,
                pos=[p[0], 0.0, p[2]], rgba=[0.9, 0.8, 0.1, 0.3], group=4)

    # --- world: light, camera, table -----------------------------------------
    world = spec.worldbody
    world.add_light(pos=[0.5, -0.4, 1.2], dir=[0.0, 0.3, -1.0], diffuse=[0.9, 0.9, 0.9])
    world.add_light(pos=[0.9, 0.5, 0.9], dir=[-0.4, -0.4, -1.0], diffuse=[0.4, 0.4, 0.4])
    world.add_body(name="camera_target", pos=[C.HOLE_NOMINAL_XY[0], C.HOLE_NOMINAL_XY[1], C.HOLE_TOP_Z_M + 0.04])
    world.add_camera(name="overview", pos=[1.25, -0.75, 0.65], mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY,
                     targetbody="camera_target", fovy=45.0)
    world.add_camera(name="closeup", pos=[0.80, -0.36, 0.30], mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY,
                     targetbody="camera_target", fovy=40.0)
    world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=[0.30, 0.40, TABLE_TOP_Z_M / 2.0], pos=[0.50, 0.0, TABLE_TOP_Z_M / 2.0],
                   contype=_ROBOT_BIT | _TASK_BIT, conaffinity=_ROBOT_BIT | _TASK_BIT,
                   friction=list(PEG_FRICTION), solref=list(STIFF_SOLREF), solimp=list(STIFF_SOLIMP),
                   rgba=[0.55, 0.45, 0.35, 1.0])

    # --- hole fixture: mocap body, 4 walls + floor ----------------------------
    fixture = world.add_body(name=FIXTURE_BODY, mocap=True,
                             pos=[C.HOLE_NOMINAL_XY[0], C.HOLE_NOMINAL_XY[1], 0.0])
    h = C.HOLE_SIDE_M / 2.0
    w = FIXTURE_OUTER_HALF_M
    top = C.HOLE_TOP_Z_M
    wall_cz = top - C.HOLE_DEPTH_M / 2.0
    wall_hz = C.HOLE_DEPTH_M / 2.0
    floor_cz = top - C.HOLE_DEPTH_M - FIXTURE_FLOOR_THICKNESS_M / 2.0
    parts = {
        "fixture_floor": ([0.0, 0.0, floor_cz], [w, w, FIXTURE_FLOOR_THICKNESS_M / 2.0]),
        "fixture_wall_xp": ([(h + w) / 2.0, 0.0, wall_cz], [(w - h) / 2.0, w, wall_hz]),
        "fixture_wall_xn": ([-(h + w) / 2.0, 0.0, wall_cz], [(w - h) / 2.0, w, wall_hz]),
        "fixture_wall_yp": ([0.0, (h + w) / 2.0, wall_cz], [h, (w - h) / 2.0, wall_hz]),
        "fixture_wall_yn": ([0.0, -(h + w) / 2.0, wall_cz], [h, (w - h) / 2.0, wall_hz]),
    }
    for name, (pos, size) in parts.items():
        fixture.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size,
                         contype=_ROBOT_BIT | _TASK_BIT, conaffinity=_ROBOT_BIT | _TASK_BIT,
                         friction=list(PEG_FRICTION), solref=list(STIFF_SOLREF), solimp=list(STIFF_SOLIMP),
                         rgba=[0.6, 0.62, 0.68, 1.0])

    # --- peg: free body ---------------------------------------------------------
    peg = world.add_body(name=PEG_BODY, pos=[C.HOLE_NOMINAL_XY[0], C.HOLE_NOMINAL_XY[1], 0.3])
    peg.add_freejoint(name="peg_free")
    peg.add_geom(name=PEG_GEOM, type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                 size=[C.PEG_RADIUS_M, C.PEG_LENGTH_M / 2.0, 0.0], mass=C.PEG_MASS_KG,
                 contype=_TASK_BIT, conaffinity=_TASK_BIT, condim=4,
                 friction=list(PEG_FRICTION), solref=list(STIFF_SOLREF), solimp=list(STIFF_SOLIMP),
                 rgba=[0.85, 0.3, 0.15, 1.0])

    # --- sensors: 18 taxels, then wrist force and torque -----------------------
    for tag in ("L", "R"):
        for i in range(C.N_TAXELS_PER_PAD):
            spec.add_sensor(name=f"touch_{tag}_{i}", type=mujoco.mjtSensor.mjSENS_TOUCH,
                            objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"taxel_{tag}_{i}")
    spec.add_sensor(name="wrist_force", type=mujoco.mjtSensor.mjSENS_FORCE,
                    objtype=mujoco.mjtObj.mjOBJ_SITE, objname=FT_SITE)
    spec.add_sensor(name="wrist_torque", type=mujoco.mjtSensor.mjSENS_TORQUE,
                    objtype=mujoco.mjtObj.mjOBJ_SITE, objname=FT_SITE)
    return spec


def build_model(menagerie_root: str = "third_party/mujoco_menagerie") -> mujoco.MjModel:
    """Compile and return the task model."""
    return build_spec(menagerie_root).compile()


def solve_arm_ik(model: mujoco.MjModel, data: mujoco.MjData, site_id: int,
                 qpos_adr: np.ndarray, dof_adr: np.ndarray, q0: np.ndarray,
                 target_pos: np.ndarray, target_quat: np.ndarray,
                 iters: int = 200, tol: float = 1e-7, damping: float = 1e-4) -> np.ndarray:
    """Kinematics-only damped-least-squares solve, used once to find the start pose.

    `data` is scratch storage: only its kinematic quantities are touched.
    """
    q = np.array(q0, dtype=float)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    quat = np.zeros(4)
    neg = np.zeros(4)
    qerr = np.zeros(4)
    err = np.zeros(6)
    lo = model.jnt_range[model.dof_jntid[dof_adr], 0]
    hi = model.jnt_range[model.dof_jntid[dof_adr], 1]
    for _ in range(iters):
        data.qpos[qpos_adr] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        err[:3] = target_pos - data.site_xpos[site_id]
        mujoco.mju_mat2Quat(quat, data.site_xmat[site_id])
        mujoco.mju_negQuat(neg, quat)
        mujoco.mju_mulQuat(qerr, target_quat, neg)
        mujoco.mju_quat2Vel(err[3:], qerr, 1.0)
        if np.linalg.norm(err) < tol:
            break
        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
        jac = np.vstack([jacp[:, dof_adr], jacr[:, dof_adr]])
        dq = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(6), err)
        q = np.clip(q + dq, lo, hi)
    return q


def export_xml(path: str = "sim/assets/scene.xml",
               menagerie_root: str = "third_party/mujoco_menagerie") -> str:
    """Write the compiled scene as MJCF for inspection and return the path."""
    spec = build_spec(menagerie_root)
    spec.compile()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(spec.to_xml())
    return path


if __name__ == "__main__":
    print(export_xml())
