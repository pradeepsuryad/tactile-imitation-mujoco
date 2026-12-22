"""Audit helper: recover each episode's true hole position from the simulator, for the leak check.

Raw episode files do not contain the true hole position (docs/PROTOCOL.md §4), so the dataset
builder cannot compare against it directly. This helper re-creates each episode's scene from its
seed and reads ``info["true_hole_xy"]``. The value is used only to test that it is absent from
the datasets; it is never written anywhere.

The recovered value is trusted only when the re-created scene reproduces the stored first frame
(same hole estimate and end-effector state), which shows that the seed maps to the same episode.

``replay_executed`` also replays every episode's ``action_executed`` array (docs/PROTOCOL.md §10.25)
from a fresh reset and checks that it reproduces every stored observation, the episode length and
the success flag exactly. The clean action labels are never sent to the simulator.
"""
from __future__ import annotations

import logging
from typing import Any, Callable

import numpy as np

LOG = logging.getLogger("data.audit")
REPRO_TOL = 1e-6
OBS_ARRAYS = ("state", "hole_estimate", "touch_taxels", "wrist_ft")
REPLAY_ACTION_KEY = "action_executed"


def default_env_factory(sigma_mm: float) -> Any:
    from sim.env import TactileInsertionEnv

    return TactileInsertionEnv(seed=0, noise_sigma_mm=sigma_mm)


def attach_truth_from_env(episodes: list, env_factory: Callable[[float], Any] = default_env_factory) -> dict:
    """Fill ``true_hole_xy`` on episodes that lack it. Returns counts for the manifest."""
    envs: dict[float, Any] = {}
    n_filled = n_not_reproduced = n_already = n_scene_differs = 0
    max_gripper_diff = 0.0
    for ep in episodes:
        if ep.true_hole_xy is not None:
            n_already += 1
            continue
        env = envs.get(ep.sigma_mm)
        if env is None:
            env = envs[ep.sigma_mm] = env_factory(ep.sigma_mm)
        obs = env.reset(seed=ep.seed)
        # Identity of the episode: the hole estimate (drawn from the same random stream as the
        # true position) and the end-effector position. The gripper width depends on the finger
        # pads, not on the episode, so it is compared separately: a difference means the raw file
        # was recorded with another scene version.
        state = np.asarray(obs["state"], dtype=np.float64)
        same = (
            np.max(np.abs(np.asarray(obs["hole_estimate"], dtype=np.float64) - ep.arrays["hole_estimate"][0])) <= REPRO_TOL
            and np.max(np.abs(state[:3] - ep.arrays["state"][0][:3])) <= REPRO_TOL
        )
        if not same:
            n_not_reproduced += 1
            continue
        gripper_diff = float(np.max(np.abs(state[3:] - ep.arrays["state"][0][3:])))
        max_gripper_diff = max(max_gripper_diff, gripper_diff)
        if gripper_diff > REPRO_TOL:
            n_scene_differs += 1
        _, _, _, _, info = env.step(np.zeros(3, dtype=np.float32))
        ep.true_hole_xy = np.asarray(info["true_hole_xy"], dtype=np.float64).reshape(2)
        n_filled += 1
    report = {
        "source": "simulator, re-created from the episode seed",
        "episodes_truth_recovered": n_filled,
        "episodes_first_frame_not_reproduced": n_not_reproduced,
        "episodes_truth_already_in_raw": n_already,
        "identity_check": "first-frame hole estimate and end-effector position within "
                          f"{REPRO_TOL:g} m of a fresh reset with the episode seed",
        "episodes_gripper_width_differs": n_scene_differs,
        "max_first_frame_gripper_width_diff_m": max_gripper_diff,
    }
    LOG.info("truth recovered from the simulator for %d episodes (%d not reproduced; %d recorded with another "
             "finger-pad geometry, max gripper-width difference %.3g m)",
             n_filled, n_not_reproduced, n_scene_differs, max_gripper_diff)
    return report


def replay_one(env: Any, ep: Any) -> dict:
    """Replay one episode's executed actions from ``env.reset(seed)``.

    Compares, at every step before the action is applied, the four observation arrays (cast to
    float32, as the rollout stores them) with the raw file, bit for bit. Also checks that the
    environment does not end the episode early and that the final success flag matches.
    """
    actions = np.asarray(ep.arrays[REPLAY_ACTION_KEY], dtype=np.float32)
    n = int(actions.shape[0])
    obs = env.reset(seed=ep.seed)
    max_diff = 0.0
    exact = True
    ended_early = False
    success = False
    for t in range(n):
        for key in OBS_ARRAYS:
            fresh = np.asarray(obs[key], dtype=np.float32)
            stored = ep.arrays[key][t]
            if not np.array_equal(fresh, stored):
                exact = False
                max_diff = max(max_diff, float(np.max(np.abs(fresh.astype(np.float64) - stored.astype(np.float64)))))
        obs, _reward, terminated, truncated, info = env.step(actions[t])
        success = bool(info["success"])
        if (terminated or truncated) and t < n - 1:
            ended_early = True
            break
    return {"exact": exact, "max_abs_obs_diff": max_diff, "ended_early": ended_early,
            "success_matches": success == bool(ep.success),
            "reproduced": exact and not ended_early and success == bool(ep.success)}


def replay_executed(episodes: list, env_factory: Callable[[float], Any] = default_env_factory) -> dict:
    """Replay ``action_executed`` for every episode. Returns counts for the manifest."""
    envs: dict[float, Any] = {}
    failed: list[dict] = []
    max_diff = 0.0
    n_steps = 0
    for ep in episodes:
        env = envs.get(ep.sigma_mm)
        if env is None:
            env = envs[ep.sigma_mm] = env_factory(ep.sigma_mm)
        r = replay_one(env, ep)
        n_steps += int(ep.arrays[REPLAY_ACTION_KEY].shape[0])
        max_diff = max(max_diff, r["max_abs_obs_diff"])
        if not r["reproduced"]:
            failed.append({"file": ep.file, "seed": int(ep.seed), **r})
    report = {
        "replayed_action": REPLAY_ACTION_KEY,
        "episodes_replayed": len(episodes),
        "steps_replayed": n_steps,
        "episodes_reproduced": len(episodes) - len(failed),
        "episodes_not_reproduced": len(failed),
        "max_abs_obs_diff": max_diff,
        "criterion": "from env.reset(seed), stepping action_executed reproduces every stored observation "
                     "(state, hole_estimate, touch_taxels, wrist_ft as float32) bit for bit, the episode "
                     "does not end early, and the final success flag matches",
        "not_reproduced": failed[:20],
    }
    LOG.info("replay of %s: %d of %d episodes reproduced exactly (%d steps; max obs diff %.3g)",
             REPLAY_ACTION_KEY, report["episodes_reproduced"], len(episodes), n_steps, max_diff)
    return report
