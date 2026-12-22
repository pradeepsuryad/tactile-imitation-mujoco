"""Touch and wrist force/torque sensor tests (docs/PROTOCOL.md §1, §2)."""
from __future__ import annotations

import numpy as np
import pytest

from tests.helpers import first_info, make_env, require, wrist_force, zero_action

CONTACT_TAXEL_N = 0.05   # contact threshold on a taxel
CONTACT_WRIST_N = 1.0    # contact threshold on the wrist force magnitude


def _settle(env, n_steps: int = 20):
    obs = env.reset()
    rows = [obs]
    info = {}
    for _ in range(n_steps):
        obs, _, _, _, info = env.step(zero_action())
        rows.append(obs)
    return rows, info


def test_taxels_about_zero_in_free_space():
    for seed in (0, 1, 2):
        rows, _ = _settle(make_env(seed=seed))
        taxels = np.stack([o["touch_taxels"] for o in rows])
        # Taxels are tared at reset (the pads squeeze the peg, so the raw reading is not zero);
        # the tared value may be slightly negative, hence the absolute value.
        worst = float(np.max(np.abs(taxels)))
        assert worst < CONTACT_TAXEL_N, f"seed {seed}: free-space taxel reads {worst:.3f} N"


def test_wrist_ft_gravity_compensated_at_rest():
    for seed in (0, 1, 2):
        rows, _ = _settle(make_env(seed=seed))
        forces = np.array([wrist_force(o) for o in rows])
        torques = np.array([np.linalg.norm(o["wrist_ft"][3:]) for o in rows])
        assert forces.max() < 1.0, f"seed {seed}: |F| at rest reaches {forces.max():.3f} N"
        assert torques.max() < 0.2, f"seed {seed}: |T| at rest reaches {torques.max():.3f} N·m"


def test_no_contact_reported_at_rest_in_free_space():
    _, info = _settle(make_env(seed=3))
    assert not info["contact_made"]
    assert info["peak_wrist_force_n"] < CONTACT_WRIST_N
    assert not info["force_violation"]


def test_free_space_motion_does_not_register_contact():
    """Moving sideways and up at the full 5 mm/step, far above the fixture, is not contact.

    `contact_made` feeds the `no_contact` failure mode (docs/PROTOCOL.md §8), so inertial loads from
    ordinary motion must not set it.
    """
    env = make_env(seed=4)
    env.reset()
    info = {}
    for action in ([0.005, 0.0, 0.0], [0.0, 0.005, 0.0], [0.0, 0.0, 0.005], [-0.005, -0.005, 0.0]):
        for _ in range(5):
            _, _, _, _, info = env.step(np.array(action, dtype=np.float32))
    assert not info["contact_made"], (
        f"contact_made set by free-space motion (peak wrist force {info['peak_wrist_force_n']:.2f} N)"
    )


@pytest.fixture(scope="module")
def press_on_fixture():
    """Press the peg onto the fixture's top face, 12 mm to the side of the true hole centre.

    Uses info['true_hole_xy'] (allowed in tests only) so the peg lands on a wall, not in the hole.
    """
    c = require("sim.constants")
    env = make_env(seed=7)
    obs = env.reset()
    free = obs
    info = first_info(env)
    target_xy = np.asarray(info["true_hole_xy"], dtype=np.float64) + np.array([0.012, 0.0])
    history = []
    steps_in_contact = 0
    for _ in range(250):
        err = target_xy - obs["state"][:2].astype(np.float64)
        action = np.zeros(3, dtype=np.float32)
        action[:2] = np.clip(err, -0.005, 0.005)
        if np.linalg.norm(err) < 0.001:
            action[2] = -0.002
        obs, _, terminated, truncated, info = env.step(action)
        history.append((obs, dict(info)))
        peg_bottom = float(obs["state"][2]) - c.PEG_BOTTOM_BELOW_EE_M
        if info["contact_made"] or peg_bottom < c.HOLE_TOP_Z_M + 0.001:
            steps_in_contact += 1
        if steps_in_contact >= 15 or terminated or truncated:
            break
    return free, history


def test_contact_raises_wrist_force(press_on_fixture):
    _, history = press_on_fixture
    peak = max(wrist_force(o) for o, _ in history)
    assert peak > CONTACT_WRIST_N, f"pressing on the fixture gave a peak |F| of only {peak:.3f} N"
    assert history[-1][1]["peak_wrist_force_n"] >= peak - 1e-3


def test_contact_raises_taxels(press_on_fixture):
    free, history = press_on_fixture
    change = max(float(np.max(np.abs(o["touch_taxels"] - free["touch_taxels"]))) for o, _ in history)
    assert change > CONTACT_TAXEL_N, f"largest taxel change on contact was {change:.4f} N"


def test_contact_sets_contact_made_and_stays_set(press_on_fixture):
    _, history = press_on_fixture
    flags = [bool(i["contact_made"]) for _, i in history]
    assert flags[-1], "contact_made never set while pressing on the fixture"
    first = flags.index(True)
    assert all(flags[first:]), "contact_made must latch for the rest of the episode"


def test_pressing_beside_the_hole_does_not_insert(press_on_fixture):
    _, history = press_on_fixture
    info = history[-1][1]
    assert not info["success"]
    assert info["insertion_depth_m"] < 0.015


def test_target_does_not_wind_up_below_a_surface():
    """docs/PROTOCOL.md §10.4: above the controller force limit a negative dz is not integrated.

    Push down at the full 5 mm/step for 40 steps beside the hole (about 170 mm of would-be
    wind-up), then command 6 steps up. With the force limit the end effector lifts by at least
    10 mm; a wound-up target would leave it pressed on the surface.
    """
    env = make_env(seed=8)
    obs = env.reset()
    info = first_info(env)
    target_xy = np.asarray(info["true_hole_xy"], dtype=np.float64) + np.array([0.012, 0.0])
    for _ in range(10):
        action = np.zeros(3, dtype=np.float32)
        action[:2] = np.clip(target_xy - obs["state"][:2], -0.005, 0.005)
        obs, *_ = env.step(action)
    for _ in range(40):
        obs, _, _, _, info = env.step(np.array([0.0, 0.0, -0.005], dtype=np.float32))
    assert info["contact_made"], "40 steps of 5 mm descent never reached the fixture"
    z_pressed = float(obs["state"][2])
    for _ in range(6):
        obs, *_ = env.step(np.array([0.0, 0.0, 0.005], dtype=np.float32))
    rise = float(obs["state"][2]) - z_pressed
    assert rise > 0.010, f"end effector rose only {rise * 1000:.1f} mm after 6 up-steps"


def test_force_violation_flag_matches_the_60n_limit(press_on_fixture):
    _, history = press_on_fixture
    for _, info in history:
        assert bool(info["force_violation"]) == bool(info["peak_wrist_force_n"] > 60.0)
