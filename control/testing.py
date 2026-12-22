"""Test-only model builder: the Menagerie Panda with an ``ee_site`` on the hand.

The task scene (``sim/``) provides its own ``ee_site``. This module exists so the
controller can be tested against the bare Menagerie model, independently of the scene.
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

# Offset of the test end-effector site from the hand body frame, along the hand z axis
# (between the fingertips).
TEST_EE_OFFSET_M: float = 0.1034
# Test probe: a sphere fixed to the hand that sticks out past the fingertips, used to
# press on a table in the force-limit test.
PROBE_OFFSET_M: float = 0.125
PROBE_RADIUS_M: float = 0.012


def _hand_body(spec: "mujoco.MjSpec"):
    if hasattr(spec, "body"):
        return spec.body("hand")
    return spec.find_body("hand")


def build_test_model(
    menagerie_root: str = "third_party/mujoco_menagerie",
    with_table: bool = False,
    table_top_z: float = 0.10,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Menagerie Panda plus an ``ee_site`` site on the hand.

    With ``with_table=True`` a rigid box (top surface at ``table_top_z``) and a probe
    sphere on the hand are added, and ``ee_site`` is placed at the probe centre.
    The returned data is reset to the "home" keyframe.
    """
    xml = Path(menagerie_root) / "franka_emika_panda" / "panda.xml"
    spec = mujoco.MjSpec.from_file(str(xml))
    spec.option.timestep = 0.002
    hand = _hand_body(spec)
    if hand is None:
        raise RuntimeError("body 'hand' not found in the Menagerie Panda model")
    site_z = PROBE_OFFSET_M if with_table else TEST_EE_OFFSET_M
    hand.add_site(name="ee_site", pos=[0.0, 0.0, site_z])
    if with_table:
        hand.add_geom(
            name="probe",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[PROBE_RADIUS_M, 0.0, 0.0],
            pos=[0.0, 0.0, PROBE_OFFSET_M],
        )
        spec.worldbody.add_geom(
            name="table",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.25, 0.25, 0.05],
            pos=[0.5, 0.0, table_top_z - 0.05],
        )
    model = spec.compile()
    data = mujoco.MjData(model)
    reset_home(model, data)
    return model, data


def reset_home(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Reset to the Menagerie "home" keyframe and run forward kinematics."""
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if key >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key)
    else:
        mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)


def geom_contact_force(model: mujoco.MjModel, data: mujoco.MjData, geom_name: str) -> float:
    """Magnitude (N) of the summed contact force on a geom, in the world frame."""
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    total = np.zeros(3)
    wrench = np.zeros(6)
    for i in range(data.ncon):
        con = data.contact[i]
        if con.geom1 != gid and con.geom2 != gid:
            continue
        mujoco.mj_contactForce(model, data, i, wrench)
        frame = np.asarray(con.frame).reshape(3, 3)
        force_world = frame.T @ wrench[:3]
        total += force_world if con.geom2 == gid else -force_world
    return float(np.linalg.norm(total))
