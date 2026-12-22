"""Regression test for the grasp contact spike (one pad briefly loses contact and the saturated
gripper drives both fingers into the peg; a taxel then reads thousands of newtons).

Protocol: move the peg 3 mm off the true hole (random direction), descend gently (2 mm/step, no
impact) onto the fixture, then press for 100 steps at -1 mm/step with uniform +-2 mm jitter on
every axis (the docs/PROTOCOL.md §10.4 force limiter stays active), 5 seeds. No unclipped, tared taxel reading may exceed 70 N, the
clamping force of one finger (docs/PROTOCOL.md §10.16).

The unclipped signal is read as in `tests/test_saturation.py`: the saturation limit is patched far
above any physical load, so the observation carries the raw (tared, 20 Hz) taxel values. The
check is strict (< 70 N): if the patched limit did not reach the environment, a spike would show
as exactly 70.0 N and still fail.

Status (GS-4, docs/PROTOCOL.md §10.23): no gripper fix met the adoption bar, so the physics stays as
frozen and the spike is a disclosed simulator artefact (results/sim/gripper_decision.json). The
raw-spike test is therefore a strict expected failure: if the physics changes so that the spike
disappears, it XPASSes and fails the suite, which forces this file to be revisited. The clipped
observation that the expert and every policy see is checked by a normal test.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.helpers import make_env, require

SEEDS = [6000, 6001, 6002, 6003, 6004]
PRESS_STEPS = 100
JITTER_M = 0.002
TAXEL_LIMIT_N = 70.0
STEP_M = 0.005


def _press_episode(seed: int) -> tuple[float, int, float]:
    """Return (largest |taxel| in N, step at which it occurred, largest |wrist force| in N)."""
    env = make_env(seed, noise_sigma_mm=2.0)
    obs = env.reset()
    rng = np.random.default_rng(seed)
    obs, _, _, _, info = env.step(np.zeros(3, dtype=np.float32))
    angle = rng.uniform(0.0, 2.0 * np.pi)
    goal_xy = np.asarray(info["true_hole_xy"], dtype=np.float64) + 0.003 * np.array([np.cos(angle), np.sin(angle)])
    worst, worst_step, worst_force = 0.0, -1, 0.0

    def record(o, step):
        nonlocal worst, worst_step, worst_force
        taxel = float(np.max(np.abs(np.asarray(o["touch_taxels"], dtype=np.float64))))
        if taxel > worst:
            worst, worst_step = taxel, step
        worst_force = max(worst_force, float(np.max(np.abs(np.asarray(o["wrist_ft"], dtype=np.float64)[:3]))))

    for step in range(10):                                   # servo over the offset point
        a = np.zeros(3)
        a[:2] = np.clip(goal_xy - obs["state"][:2], -STEP_M, STEP_M)
        obs, *_ = env.step(a.astype(np.float32))
        record(obs, step)
    for step in range(10, 25):                               # gentle descent (2 mm/step) onto the fixture top
        a = np.zeros(3)
        a[:2] = np.clip(goal_xy - obs["state"][:2], -STEP_M, STEP_M)
        a[2] = -0.002
        obs, *_ = env.step(a.astype(np.float32))
        record(obs, step)
    for step in range(25, 25 + PRESS_STEPS):                 # press with +-2 mm jitter
        a = np.clip(goal_xy - obs["state"][:2], -STEP_M, STEP_M)
        a = np.array([a[0], a[1], -0.001]) + rng.uniform(-JITTER_M, JITTER_M, 3)
        obs, _, terminated, truncated, info = env.step(a.astype(np.float32))
        record(obs, step)
        if terminated or truncated:
            break
    return worst, worst_step, worst_force


@pytest.mark.xfail(strict=True, reason="The grasp contact spike is a disclosed simulator artefact: no GS-4 "
                   "gripper fix met the docs/PROTOCOL.md §10.23 bar and the physics was left unchanged; "
                   "see results/sim/gripper_decision.json")
def test_no_taxel_spike_when_pressing_with_jitter(monkeypatch):
    const = require("sim.constants")
    if not hasattr(const, "TAXEL_RANGE_N"):
        pytest.skip("sim/constants.py has no TAXEL_RANGE_N (docs/PROTOCOL.md §10.16 not landed)")
    env_mod = require("sim.env")
    monkeypatch.setattr(const, "TAXEL_RANGE_N", 1e12)        # read the unclipped taxel signal
    if hasattr(env_mod, "TAXEL_RANGE_N"):
        monkeypatch.setattr(env_mod, "TAXEL_RANGE_N", 1e12)
    results = {seed: _press_episode(seed) for seed in SEEDS}
    bad = {s: r for s, r in results.items() if not r[0] < TAXEL_LIMIT_N}
    summary = ", ".join(f"seed {s}: max |taxel| {r[0]:.1f} N at step {r[1]}, max |F_axis| {r[2]:.1f} N"
                        for s, r in results.items())
    assert not bad, f"unclipped taxel reading reached {TAXEL_LIMIT_N} N in {len(bad)} of {len(SEEDS)} episodes: {summary}"


def test_observed_channels_clipped_when_pressing_with_jitter():
    """Under the same press-with-jitter protocol, the observation the expert and every policy see
    stays within the docs/PROTOCOL.md §10.16 saturation limits (the clip bounds the disclosed spike)."""
    const = require("sim.constants")
    if not hasattr(const, "TAXEL_RANGE_N"):
        pytest.skip("sim/constants.py has no TAXEL_RANGE_N (docs/PROTOCOL.md §10.16 not landed)")
    for seed in SEEDS:
        taxel, _, force = _press_episode(seed)
        assert taxel <= const.TAXEL_RANGE_N, f"seed {seed}: observed |taxel| {taxel:.3f} N > {const.TAXEL_RANGE_N} N"
        assert force <= const.WRIST_FORCE_RANGE_N, (
            f"seed {seed}: observed |F_axis| {force:.3f} N > {const.WRIST_FORCE_RANGE_N} N")
