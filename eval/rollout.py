"""Roll out one evaluation episode and score it (docs/PROTOCOL.md §8).

``run_episode(policy_runner, env_seed, sigma_mm)`` returns one per-episode
record. The policy only ever receives the observation dict. ``info`` is read
here for scoring and labelling and is never passed on, so
``info["true_hole_xy"]`` cannot reach a policy input.
"""
from __future__ import annotations

import inspect
import math
from typing import Any, Callable, Protocol

import numpy as np

from eval.metrics import classify_failure, is_force_violation_sustained, sustained_peak_force
from eval.protocol import CONTACT_FORCE_THRESHOLD_N, CONTROL_HZ, MAX_STEPS, sigma_value
from sim.constants import TAXEL_RANGE_N, WRIST_FORCE_RANGE_N, WRIST_TORQUE_RANGE_NM

OBS_KEYS: tuple[str, ...] = ("state", "hole_estimate", "touch_taxels", "wrist_ft")


class Policy(Protocol):
    """What the rollout needs from a policy: the ``PolicyRunner`` interface
    (docs/PROTOCOL.md §7 and §10.11), which the scripted expert (§4) also
    satisfies. ``reset`` may take an optional ``seed`` (see ``reset_policy``)."""

    def reset(self) -> None: ...
    def act(self, obs: dict) -> np.ndarray: ...


def make_env(seed: int, sigma_mm: float) -> Any:
    """Create the real environment (imported lazily so the statistics and the
    summary code can be used without the simulator)."""
    from sim.env import TactileInsertionEnv

    return TactileInsertionEnv(seed=int(seed), noise_sigma_mm=float(sigma_mm), render=False, max_steps=MAX_STEPS)


def reset_policy(policy_runner: Any, eval_seed: int) -> None:
    """Start-of-episode reset (docs/PROTOCOL.md §10.11).

    A runner whose ``reset`` takes a ``seed`` is called as
    ``reset(seed=eval_seed)``: this is how ``PolicyRunner`` seeds the sampling
    noise of Diffusion Policy, so it is reproducible and identical for the
    touch and notouch runs on the same evaluation seed. A policy with a plain
    ``reset()`` (the scripted expert, which is built with its seed) is reset
    without arguments.
    """
    try:
        takes_seed = "seed" in inspect.signature(policy_runner.reset).parameters
    except (TypeError, ValueError):
        takes_seed = False
    if takes_seed:
        policy_runner.reset(seed=int(eval_seed))
    else:
        policy_runner.reset()


def _finite(x: Any) -> bool:
    return bool(np.all(np.isfinite(np.asarray(x, dtype=np.float64))))


def _obs_finite(obs: dict) -> bool:
    return all(_finite(obs[k]) for k in OBS_KEYS)


def _xy_dist_from_estimate(obs: dict) -> float:
    """Horizontal distance (m) between the end-effector and the hole estimate."""
    xy = np.asarray(obs["state"], dtype=np.float64)[:2]
    est = np.asarray(obs["hole_estimate"], dtype=np.float64)[:2]
    return float(np.linalg.norm(xy - est))


def _in_contact(obs: dict) -> bool:
    """Per-step contact: wrist force magnitude above ``CONTACT_FORCE_THRESHOLD_N``."""
    f = np.asarray(obs["wrist_ft"], dtype=np.float64)[:3]
    return float(np.linalg.norm(f)) > CONTACT_FORCE_THRESHOLD_N


TRACE_DECIMALS = 4  # stored per-step force, in N (0.1 mN); the sustained peak is computed before rounding


def step_wrist_force_n(info: dict, obs: dict, prev_peak_n: float) -> tuple[float, str, bool]:
    """Unclipped, filtered wrist-force magnitude of this control step (docs/PROTOCOL.md §10.24).

    Returns ``(force_n, source, lower_bound)``.

    * If the environment reports it (``info["wrist_force_n"]``), that value is used (source ``"info"``).
    * Otherwise it is rebuilt from what the environment already gives (source ``"peak_and_obs"``):
      ``info["peak_wrist_force_n"]`` is the running maximum of exactly this magnitude, so on a step
      where it rises, the step's value *is* the new peak (exact). On any other step the value is at
      most the peak, and equals ``norm(obs["wrist_ft"][:3])`` whenever no force component is at the
      §10.16 clip; it is taken as ``min(norm, peak)``. If a component is clipped, the clipped norm is
      a lower bound (``lower_bound`` is True). Such a step reads at least the clip level (150 N),
      far above the 60 N threshold, so the violation decision is unchanged; only the size of the
      sustained peak can be understated, and the number of such steps is recorded.
    """
    if info.get("wrist_force_n") is not None:
        return float(info["wrist_force_n"]), "info", False
    peak = float(info.get("peak_wrist_force_n", 0.0))
    if peak > prev_peak_n:
        return peak, "peak_and_obs", False
    f = np.asarray(obs["wrist_ft"], dtype=np.float64)[:3]
    clipped = bool(np.any(np.abs(f) >= WRIST_FORCE_RANGE_N - 1e-3))
    return min(float(np.linalg.norm(f)), peak), "peak_and_obs", clipped


def _finite_or_zero(x: Any) -> tuple[float, bool]:
    """Return ``(value, was_finite)``; a non-finite value becomes 0.0 so the
    record stays valid JSON (the episode is then flagged ``nonfinite``)."""
    v = float(x)
    return (v, True) if math.isfinite(v) else (0.0, False)


def run_episode(
    policy_runner: Policy,
    env_seed: int,
    sigma_mm: float,
    env: Any | None = None,
    max_steps: int = MAX_STEPS,
    meta: dict[str, Any] | None = None,
    env_factory: Callable[[int, float], Any] = make_env,
) -> dict[str, Any]:
    """Run one episode and return its per-episode record.

    Parameters
    ----------
    policy_runner : object with ``reset()`` and ``act(obs) -> action (3,)``.
    env_seed      : evaluation seed; the environment is reset with it, so the
                    hole position and the estimate noise are the same for every
                    policy evaluated on this seed (paired episodes).
    sigma_mm      : standard deviation of the hole-estimate noise.
    env           : optional environment to reuse (it must have been built with
                    the same ``sigma_mm``); it is reset with ``env_seed``.
                    When omitted, a fresh one is created.
    meta          : identity fields merged into the record (``run``, ``policy``,
                    ``obs``, ``seed``, ``policy_impl``).

    The record has every field of docs/PROTOCOL.md §8 plus the inputs of the
    failure-mode rules: ``contact_fraction`` (share of control steps with wrist
    force above the contact threshold, counted from first contact),
    ``max_xy_dist_from_estimate_m`` and ``nonfinite``. Three more fields are
    for analysis only: ``estimate_error_mm`` (distance between the estimate and
    the true hole, a per-episode difficulty covariate that is identical for
    every run on the same seed and sigma), ``final_xy_error_mm`` (horizontal
    distance between the end-effector and the true hole at the last step) and
    ``peg_dropped`` (the environment's slip flag, when it provides one).

    An episode ends on success, on the step limit, or immediately if the policy
    returns a non-finite action or the observation becomes non-finite (the
    action is not sent to the simulator; the episode is labelled ``diverged``).
    """
    if env is None:
        env = env_factory(int(env_seed), float(sigma_mm))
    obs = env.reset(seed=int(env_seed))
    reset_policy(policy_runner, int(env_seed))

    estimate0 = np.asarray(obs["hole_estimate"], dtype=np.float64).copy()
    steps = 0
    contact_steps = 0
    n_taxel_sat = 0  # control steps whose observation hit the §10.16 clip (any channel), every policy alike
    n_wrist_sat = 0
    contact_made = False
    nonfinite = not _obs_finite(obs)
    max_dist = _xy_dist_from_estimate(obs) if not nonfinite else float("inf")
    info: dict[str, Any] = {}
    force_trace: list[float] = []  # docs/PROTOCOL.md §10.24: unclipped wrist |F| per control step
    trace_sources: set[str] = set()
    n_lower_bound = 0
    prev_peak = 0.0

    while not nonfinite and steps < max_steps:
        try:
            action = np.asarray(policy_runner.act(obs), dtype=np.float32).reshape(-1)
        except RuntimeError as exc:
            # policies.infer.PolicyRunner raises on a non-finite network output;
            # that is an outcome of the episode (diverged), not a harness error.
            if "non-finite" not in str(exc):
                raise
            nonfinite = True
            break
        if action.shape != (3,) or not _finite(action):
            nonfinite = True
            break
        obs, _reward, terminated, truncated, info = env.step(action)
        steps += 1
        if not _obs_finite(obs):
            nonfinite = True
            break
        max_dist = max(max_dist, _xy_dist_from_estimate(obs))
        f_step, f_src, f_lb = step_wrist_force_n(info, obs, prev_peak)
        if math.isfinite(f_step):
            force_trace.append(f_step)
            trace_sources.add(f_src)
            n_lower_bound += int(f_lb)
        prev_peak = max(prev_peak, float(info.get("peak_wrist_force_n", 0.0)))
        n_taxel_sat += int(bool(np.any(np.abs(np.asarray(obs["touch_taxels"])) >= TAXEL_RANGE_N - 1e-3)))
        ft = np.abs(np.asarray(obs["wrist_ft"], dtype=np.float64))
        n_wrist_sat += int(bool(np.any(ft[:3] >= WRIST_FORCE_RANGE_N - 1e-3) or np.any(ft[3:] >= WRIST_TORQUE_RANGE_NM - 1e-3)))
        contact_made = contact_made or bool(info["contact_made"])
        # Counted only once the peg has touched the fixture or the table, so
        # inertial force transients in free space are not mistaken for contact.
        contact_steps += int(contact_made and _in_contact(obs))
        if terminated or truncated:
            break

    depth, ok_depth = _finite_or_zero(info.get("insertion_depth_m", 0.0))
    peak, ok_peak = _finite_or_zero(info.get("peak_wrist_force_n", 0.0))
    nonfinite = nonfinite or not (ok_depth and ok_peak)
    success = bool(info.get("success", False)) and not nonfinite
    contact_fraction = contact_steps / steps if steps > 0 else 0.0
    if "true_hole_xy" in info:
        true_xy = np.asarray(info["true_hole_xy"], dtype=np.float64)
        estimate_error_mm = float(1000.0 * np.linalg.norm(estimate0 - true_xy))
        final_xy = np.asarray(obs["state"], dtype=np.float64)[:2]
        final_xy_error_mm = float(1000.0 * np.linalg.norm(final_xy - true_xy)) if _finite(final_xy) else None
    else:
        estimate_error_mm = None
        final_xy_error_mm = None
    max_dist_out = float(max_dist) if math.isfinite(max_dist) else None
    sustained = sustained_peak_force(force_trace)

    record: dict[str, Any] = dict(meta or {})
    record.update(
        sigma_mm=sigma_value(sigma_mm),
        eval_seed=int(env_seed),
        success=success,
        steps=int(steps),
        time_s=steps / CONTROL_HZ,
        insertion_depth_m=depth,
        peak_wrist_force_n=peak,
        force_violation=bool(info.get("force_violation", False)),
        contact_made=bool(contact_made),
        failure_mode=classify_failure(
            success=success,
            contact_made=contact_made,
            contact_fraction=contact_fraction,
            insertion_depth_m=depth,
            max_xy_dist_from_estimate_m=float("inf") if max_dist_out is None else max_dist_out,
            nonfinite=nonfinite,
            final_xy_error_m=float("inf") if final_xy_error_mm is None else final_xy_error_mm / 1000.0,  # depth gate
        ),
        contact_fraction=contact_fraction,
        max_xy_dist_from_estimate_m=max_dist_out,
        nonfinite=bool(nonfinite),
        estimate_error_mm=estimate_error_mm,
        final_xy_error_mm=final_xy_error_mm,
        peg_dropped=bool(info["peg_dropped"]) if "peg_dropped" in info else None,
        n_taxel_saturated_steps=int(n_taxel_sat),
        n_wrist_saturated_steps=int(n_wrist_sat),
        # docs/PROTOCOL.md §10.24
        sustained_peak_wrist_force_n=float(sustained),
        force_violation_sustained=is_force_violation_sustained(sustained),
        wrist_force_trace_n=[round(v, TRACE_DECIMALS) for v in force_trace],
        wrist_force_trace_source=("+".join(sorted(trace_sources)) if trace_sources else None),
        n_wrist_force_lower_bound_steps=int(n_lower_bound),
    )
    return record
