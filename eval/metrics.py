"""Failure-mode rules and the summary aggregation (docs/PROTOCOL.md §8).

Two parts:

1. **Failure modes.** Every episode gets exactly one label from
   ``FAILURE_MODES``. Each rule is a small predicate with its own docstring;
   ``classify_failure`` applies them in a fixed order of precedence.
2. **Summary.** ``summarize(records)`` turns per-episode records (the lines of
   ``results/eval/*.jsonl``) into the ``results/summary.json`` structure.

Nothing here touches the simulator, so every number can be recomputed from the
jsonl files alone (``python -m eval.recompute_check`` does exactly that with a
separate implementation).
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from eval import extra_stats, stats
from eval.protocol import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    DIVERGE_RADIUS_M,
    EXPERT_RUN,
    FAILURE_MODES,
    FORCE_LIMIT_N,
    SUSTAINED_FORCE_WINDOW_STEPS,
    JAM_MIN_DEPTH_M,
    OBS_MODES,
    OVER_OPENING_RADIUS_M,
    POLICIES,
    PROTOCOL,
    SIGMAS_MM,
    STUCK_CONTACT_FRACTION,
    STUCK_MAX_DEPTH_M,
    SUCCESS_DEPTH_M,
    TRAIN_SEEDS,
    result_filename,
    sigma_value,
)

# Fields every per-episode record must carry (docs/PROTOCOL.md §8).
RECORD_FIELDS: tuple[str, ...] = (
    "run", "policy", "obs", "seed", "sigma_mm", "eval_seed", "success", "steps", "time_s",
    "insertion_depth_m", "peak_wrist_force_n", "force_violation", "contact_made", "failure_mode",
)
# Extra per-episode fields written by eval/rollout.py. The first three are the
# inputs of the failure-mode rules, so a label can be re-derived from its record.
EXTRA_RECORD_FIELDS: tuple[str, ...] = (
    "contact_fraction", "max_xy_dist_from_estimate_m", "nonfinite", "estimate_error_mm",
    "final_xy_error_mm", "peg_dropped", "policy_impl",
    # docs/PROTOCOL.md §10.24 (wrist_force_trace_n is the per-step input, so recompute_check can redo it)
    "sustained_peak_wrist_force_n", "force_violation_sustained", "wrist_force_trace_n",
    "wrist_force_trace_source", "n_wrist_force_lower_bound_steps",
)
FAILURE_ONLY_MODES: tuple[str, ...] = tuple(m for m in FAILURE_MODES if m != "none")
# Episode time limit, MAX_STEPS / CONTROL_HZ (docs/PROTOCOL.md §1); failures count at this time in median_time_s_capped.
TIME_LIMIT_S: float = 15.0


# --------------------------------------------------------------------------
# Failure-mode rules
# --------------------------------------------------------------------------
def is_none(success: bool) -> bool:
    """``none``: the episode succeeded (peg bottom at least 15 mm below the
    hole's top surface within the step limit). A success is never given a
    failure label, whatever else happened during the episode."""
    return bool(success)


def is_diverged(max_xy_dist_from_estimate_m: float, nonfinite: bool) -> bool:
    """``diverged``: the end-effector left the 80 mm radius around the hole
    estimate (horizontal distance, at any control step), or a non-finite value
    (NaN/inf) appeared in the action or the observation.

    The arm starts above the nominal hole position, at most about 30 mm from
    any estimate, so "left the radius" means the policy drove away from the
    task. A non-finite maximum distance also counts.
    """
    if bool(nonfinite):
        return True
    d = float(max_xy_dist_from_estimate_m)
    return (not math.isfinite(d)) or d > DIVERGE_RADIUS_M


def is_no_contact(contact_made: bool) -> bool:
    """``no_contact``: the peg never touched anything during the episode
    (the environment's ``contact_made`` flag was never set)."""
    return not bool(contact_made)


def is_jammed(insertion_depth_m: float) -> bool:
    """``jammed``: at the end of the episode the peg is partly inserted, with a
    depth of at least 1 mm but less than the 15 mm success depth."""
    d = float(insertion_depth_m)
    return JAM_MIN_DEPTH_M <= d < SUCCESS_DEPTH_M


def is_stuck_on_surface(contact_fraction: float, insertion_depth_m: float) -> bool:
    """``stuck_on_surface``: in contact for at least 60% of the control steps
    while the final insertion depth is below 1 mm (pressing on the fixture's
    top surface without finding the hole)."""
    return float(contact_fraction) >= STUCK_CONTACT_FRACTION and float(insertion_depth_m) < STUCK_MAX_DEPTH_M


def over_opening(final_xy_error_m: float | None) -> bool:
    """The peg ended over the hole's opening: final horizontal distance from the true hole centre at most
    ``HOLE_SIDE_M / 2 + CLEARANCE_M`` (11 mm). ``None`` (not measured) counts as not over the opening.

    Depth gate: ``insertion_depth_m`` is the peg bottom's height below the hole top wherever the peg is, so a
    peg pressed onto the table beside the fixture reads 30 to 40 mm. Depth is only a depth over the opening;
    elsewhere it is treated as 0 (not inserted) by every rule and by any summary of depth."""
    return final_xy_error_m is not None and math.isfinite(float(final_xy_error_m)) \
        and float(final_xy_error_m) <= OVER_OPENING_RADIUS_M


def classify_failure(
    success: bool,
    contact_made: bool,
    contact_fraction: float,
    insertion_depth_m: float,
    max_xy_dist_from_estimate_m: float,
    nonfinite: bool,
    final_xy_error_m: float | None = 0.0,
) -> str:
    """Label one episode with exactly one failure mode.

    Order of precedence (first match wins):

    1. ``none``              success
    2. ``diverged``          left the 80 mm radius around the estimate, or NaN
    3. ``no_contact``        never made contact
    4. ``jammed``            final depth in [1 mm, 15 mm)
    5. ``stuck_on_surface``  contact for >= 60% of the episode, final depth < 1 mm
    6. ``timeout_searching`` any other episode that ran out of steps (for
       example, intermittent contact while searching around the hole)

    ``diverged`` comes before the contact-based rules because an arm that left
    the task region can be in or out of contact by accident; where it ended up
    is the more informative label.

    Depth gate: rules 4 and 5 use the depth only when the peg ended over
    the opening (``over_opening``: final xy error <= 11 mm); otherwise the depth
    is taken as 0. So an episode that ends beside the fixture is ``diverged``
    if it left the 80 mm radius, else ``stuck_on_surface`` (contact >= 60%) or
    ``timeout_searching``; it is never ``jammed``. A dropped peg has no label of
    its own: it is labelled by these rules (``peg_dropped`` is recorded beside).
    ``eval/rollout.py`` and ``classify_record`` always pass ``final_xy_error_m``;
    the default 0.0 (over the opening) exists only for direct calls in tests.
    """
    depth = float(insertion_depth_m) if over_opening(final_xy_error_m) else 0.0
    if is_none(success):
        return "none"
    if is_diverged(max_xy_dist_from_estimate_m, nonfinite):
        return "diverged"
    if is_no_contact(contact_made):
        return "no_contact"
    if is_jammed(depth):
        return "jammed"
    if is_stuck_on_surface(contact_fraction, depth):
        return "stuck_on_surface"
    return "timeout_searching"


def classify_record(rec: dict[str, Any]) -> str:
    """Re-derive the failure mode of a per-episode record from its own fields.

    ``max_xy_dist_from_estimate_m`` is stored as ``null`` when it was not
    finite; that is read back as infinity (so the episode is ``diverged``).
    """
    dist = rec["max_xy_dist_from_estimate_m"]
    fxy = rec.get("final_xy_error_mm")
    return classify_failure(
        final_xy_error_m=float("inf") if fxy is None else float(fxy) / 1000.0,
        success=rec["success"],
        contact_made=rec["contact_made"],
        contact_fraction=rec["contact_fraction"],
        insertion_depth_m=rec["insertion_depth_m"],
        max_xy_dist_from_estimate_m=float("inf") if dist is None else dist,
        nonfinite=rec["nonfinite"],
    )


# --------------------------------------------------------------------------
# Sustained force (docs/PROTOCOL.md §10.24)
# --------------------------------------------------------------------------
def rolling_median_prefix(trace: Iterable[float], window: int = SUSTAINED_FORCE_WINDOW_STEPS) -> list[float]:
    """Median of the last ``window`` values at every step. Before ``window`` values exist, the
    median of the available prefix is used (step 1: the value itself; step 2: the mean of the two)."""
    x = [float(v) for v in trace]
    return [float(np.median(x[max(0, i + 1 - window): i + 1])) for i in range(len(x))]


def sustained_peak_force(trace: Iterable[float], window: int = SUSTAINED_FORCE_WINDOW_STEPS) -> float:
    """``sustained_peak_wrist_force_n``: the episode maximum of the rolling median of the unclipped
    wrist-force magnitude over ``window`` control steps. A load that lasts a single control step
    (a simulator contact spike) cannot raise it above the surrounding level, because it is
    never the median of a full window. An episode with no steps has 0.0, like ``peak_wrist_force_n``."""
    med = rolling_median_prefix(trace, window)
    return max(med) if med else 0.0


def is_force_violation_sustained(sustained_peak_n: float) -> bool:
    """``force_violation_sustained``: the sustained peak above the same threshold as ``force_violation``."""
    return float(sustained_peak_n) > FORCE_LIMIT_N


def _sustained_block(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-condition §10.24 fields; ``None`` when any record predates them."""
    if not recs or not all("sustained_peak_wrist_force_n" in r for r in recs):
        return {"mean_sustained_peak_force_n": None, "force_violation_sustained_rate": None}
    return {
        "mean_sustained_peak_force_n": float(np.mean([float(r["sustained_peak_wrist_force_n"]) for r in recs])),
        "force_violation_sustained_rate": sum(1 for r in recs if r["force_violation_sustained"]) / len(recs),
    }


# --------------------------------------------------------------------------
# Reading per-episode records
# --------------------------------------------------------------------------
def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read one jsonl file into a list of records (blank lines are skipped)."""
    out: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def load_eval_dir(eval_dir: str | Path) -> list[dict[str, Any]]:
    """Read every ``*.jsonl`` file in ``eval_dir`` (sorted by file name)."""
    records: list[dict[str, Any]] = []
    for path in sorted(Path(eval_dir).glob("*.jsonl")):
        records.extend(read_jsonl(path))
    return records


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------
def _rate_block(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Success rate, Wilson interval, time, force and failure-mode counts for a set of episodes."""
    n = len(recs)
    k = sum(1 for r in recs if r["success"])
    ci = stats.wilson_ci(k, n)
    times = [float(r["time_s"]) for r in recs if r["success"]]
    modes = {m: 0 for m in FAILURE_ONLY_MODES}
    for r in recs:
        if r["failure_mode"] != "none":
            modes[r["failure_mode"]] += 1
    return {
        "success_rate": k / n,
        "success_ci95": [ci[0], ci[1]],
        "n_episodes": n,
        "n_success": k,
        "median_time_s_success": float(np.median(times)) if times else None,
        "mean_peak_force_n": float(np.mean([float(r["peak_wrist_force_n"]) for r in recs])),
        "force_violation_rate": sum(1 for r in recs if r["force_violation"]) / n,
        "failure_modes": modes,
        **_sustained_block(recs),  # docs/PROTOCOL.md §10.24
    }


def condition_summary(recs: list[dict[str, Any]], policy: str, obs: str, sigma_mm: float) -> dict[str, Any]:
    """One entry of ``summary["conditions"]``: all training seeds of one
    (policy, obs, sigma) pooled, plus the per-training-seed success rates."""
    seeds = sorted({int(r["seed"]) for r in recs})
    per_seed = []
    for s in seeds:
        rs = [r for r in recs if int(r["seed"]) == s]
        per_seed.append(sum(1 for r in rs if r["success"]) / len(rs))
    block = _rate_block(recs)
    # docs/PROTOCOL.md §10.19: interval with the evaluation seed as the cluster, and time with failures at 15 s
    _s, _e, table = extra_stats._table(recs)  # raises if a (training seed, eval seed) episode is missing
    clustered = extra_stats.clustered_wilson_ci(table.mean(axis=0), int(table.size))
    capped = [float(r["time_s"]) if r["success"] else TIME_LIMIT_S for r in recs]
    return {
        "policy": policy,
        "obs": obs,
        "sigma_mm": sigma_value(sigma_mm),
        "success_rate": block["success_rate"],
        "success_ci95": block["success_ci95"],
        "n_episodes": block["n_episodes"],
        "per_seed_success": per_seed,
        "median_time_s_success": block["median_time_s_success"],
        "mean_peak_force_n": block["mean_peak_force_n"],
        "force_violation_rate": block["force_violation_rate"],
        "failure_modes": block["failure_modes"],
        # docs/PROTOCOL.md §10.24: force without single-step simulator spikes (None if a record predates the field)
        "mean_sustained_peak_force_n": block["mean_sustained_peak_force_n"],
        "force_violation_sustained_rate": block["force_violation_sustained_rate"],
        # docs/PROTOCOL.md §10.19 extras
        "success_ci95_clustered": [float(x) for x in clustered["success_ci95_clustered"]],
        "design_effect": clustered["design_effect"],
        "n_effective": clustered["n_effective"],
        "median_time_s_capped": float(np.median(capped)),
        # share of episodes with >= 1 control step at the §10.16 taxel clip (None if a record predates the field)
        "taxel_saturation_episode_rate": (
            sum(1 for r in recs if int(r["n_taxel_saturated_steps"]) >= 1) / len(recs)
            if all("n_taxel_saturated_steps" in r for r in recs) else None),
        # extras (not in the docs/PROTOCOL.md §8 example; kept for recomputation)
        "n_success": block["n_success"],
        "seeds": seeds,
    }


def train_seeds(recs: list[dict[str, Any]]) -> list[int]:
    """Sorted training seeds present in a set of episode records."""
    return sorted({int(r["seed"]) for r in recs})


def comparison_summary(
    touch: list[dict[str, Any]],
    notouch: list[dict[str, Any]],
    policy: str,
    sigma_mm: float,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """One entry of ``summary["comparisons"]``: touch minus notouch for one
    (policy, sigma).

    * ``touch_minus_notouch``: difference of the pooled success rates.
    * ``paired_bootstrap_ci95``: for each evaluation seed, the mean success of
      the touch runs minus the mean success of the notouch runs on that seed;
      the evaluation seeds are then resampled (see ``stats.paired_bootstrap_ci``).
    * ``mcnemar_p``: exact McNemar test on paired episodes. A pair is the touch
      and the notouch network with the same training seed, on the same
      evaluation seed. The pairs share evaluation seeds across training seeds,
      so they are not fully independent; read the p-value with that in mind.

    The two arms must have the same training seeds (a balanced comparison);
    otherwise a ``ValueError`` is raised. ``summarize`` does not compute an
    unbalanced comparison and lists it under ``skipped_comparisons`` instead.
    """
    eval_seeds = sorted({int(r["eval_seed"]) for r in touch})
    if eval_seeds != sorted({int(r["eval_seed"]) for r in notouch}):
        raise ValueError(f"touch and notouch eval seeds differ for {policy} sigma={sigma_mm}")

    def by_key(recs: list[dict[str, Any]]) -> dict[tuple[int, int], bool]:
        return {(int(r["seed"]), int(r["eval_seed"])): bool(r["success"]) for r in recs}

    t, n = by_key(touch), by_key(notouch)
    seeds = train_seeds(touch)
    if seeds != train_seeds(notouch):
        raise ValueError(
            f"{policy} sigma={sigma_mm}: touch training seeds {seeds} != notouch training seeds "
            f"{train_seeds(notouch)}; the comparison would not be balanced"
        )
    diffs = []
    for e in eval_seeds:
        t_mean = sum(t[(s, e)] for s in seeds) / len(seeds)
        n_mean = sum(n[(s, e)] for s in seeds) / len(seeds)
        diffs.append(t_mean - n_mean)
    ci = stats.paired_bootstrap_ci(diffs, n_resamples=n_resamples, seed=bootstrap_seed)

    pairs = [(s, e) for s in seeds for e in eval_seeds]
    t_only, n_only = stats.mcnemar_counts([t[k] for k in pairs], [n[k] for k in pairs])
    # docs/PROTOCOL.md §10.19: exact sign-flip test on the per-eval-seed differences (integer counts), per-seed rates
    _ts, _te, tt = extra_stats._table(touch)
    _ns, _ne, nn = extra_stats._table(notouch)
    v = (tt.sum(axis=0) - nn.sum(axis=0)).astype(np.int64)  # same training seeds in both arms (checked above)
    pt, pn = tt.mean(axis=1), nn.mean(axis=1)
    return {
        "policy": policy,
        "sigma_mm": sigma_value(sigma_mm),
        "touch_minus_notouch": float(np.mean(diffs)),
        "paired_bootstrap_ci95": [ci[0], ci[1]],
        "mcnemar_p": stats.mcnemar_exact(t_only, n_only),
        # docs/PROTOCOL.md §10.19 extras (signflip_p_holm is added by summarize, over the comparisons present)
        "signflip_p": float(extra_stats.signflip_exact_p(v.tolist())),
        "per_seed_touch": [float(x) for x in pt],
        "per_seed_notouch": [float(x) for x in pn],
        "seed_ranges_overlap": bool(not (pt.min() > pn.max() or pn.min() > pt.max())),
        # extras (not in the docs/PROTOCOL.md §8 example; kept for recomputation)
        "train_seeds": seeds,
        "n_eval_seeds": len(eval_seeds),
        "n_pairs": len(pairs),
        "touch_only_success": t_only,
        "notouch_only_success": n_only,
    }


def check_records(records: Iterable[dict[str, Any]]) -> None:
    """Structural checks before aggregation; raises ``ValueError`` on a problem.

    * every record has the docs/PROTOCOL.md §8 fields and a known failure mode;
    * no (run, sigma, eval_seed) appears twice;
    * at each sigma, every run was evaluated on the same list of eval seeds
      (the comparison is only paired if this holds).
    """
    seen: set[tuple[str, float, int]] = set()
    seeds_by_run: dict[tuple[float, str], set[int]] = {}
    for r in records:
        missing = [f for f in RECORD_FIELDS if f not in r]
        if missing:
            raise ValueError(f"record is missing fields {missing}: {r}")
        if r["failure_mode"] not in FAILURE_MODES:
            raise ValueError(f"unknown failure mode {r['failure_mode']!r}")
        key = (r["run"], float(r["sigma_mm"]), int(r["eval_seed"]))
        if key in seen:
            raise ValueError(f"duplicate episode {key}")
        seen.add(key)
        seeds_by_run.setdefault((float(r["sigma_mm"]), r["run"]), set()).add(int(r["eval_seed"]))
    by_sigma: dict[float, dict[str, set[int]]] = {}
    for (sigma, run), seeds in seeds_by_run.items():
        by_sigma.setdefault(sigma, {})[run] = seeds
    for sigma, runs in by_sigma.items():
        ref_run = sorted(runs)[0]
        for run, seeds in runs.items():
            if seeds != runs[ref_run]:
                raise ValueError(
                    f"sigma={sigma}: runs {ref_run!r} and {run!r} were evaluated on different eval seeds"
                )


def summarize(
    records: list[dict[str, Any]],
    generated_at: str | None = None,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Build the ``results/summary.json`` structure from per-episode records.

    Conditions are listed in a fixed order (policy, obs, sigma). A condition,
    comparison or expert entry appears only if episodes for it exist; nothing
    is filled in for missing data.
    """
    check_records(records)
    sigmas = sorted({float(r["sigma_mm"]) for r in records})

    def select(policy: str, obs: str, sigma: float) -> list[dict[str, Any]]:
        return [
            r for r in records
            if r["policy"] == policy and r["obs"] == obs and float(r["sigma_mm"]) == sigma
        ]

    conditions, comparisons, expert = [], [], []
    skipped_comparisons: list[dict[str, Any]] = []
    for policy in POLICIES:
        for obs in OBS_MODES:
            for sigma in sigmas:
                recs = select(policy, obs, sigma)
                if recs:
                    conditions.append(condition_summary(recs, policy, obs, sigma))
    for policy in POLICIES:
        for sigma in sigmas:
            touch, notouch = select(policy, "touch", sigma), select(policy, "notouch", sigma)
            if not (touch and notouch):
                continue
            t_eval = sorted({int(r["eval_seed"]) for r in touch})
            n_eval = sorted({int(r["eval_seed"]) for r in notouch})
            if train_seeds(touch) != train_seeds(notouch) or t_eval != n_eval:
                skipped_comparisons.append({
                    "policy": policy, "sigma_mm": sigma_value(sigma),
                    "reason": "touch and notouch were evaluated for different training seeds or eval seeds",
                    "touch_train_seeds": train_seeds(touch), "notouch_train_seeds": train_seeds(notouch),
                    "touch_n_eval_seeds": len(t_eval), "notouch_n_eval_seeds": len(n_eval),
                })
                continue
            comparisons.append(comparison_summary(touch, notouch, policy, sigma, n_resamples, bootstrap_seed))
    # Holm over the comparisons present (docs/PROTOCOL.md §10.19)
    for c, adj in zip(comparisons, extra_stats.holm_adjust([c["signflip_p"] for c in comparisons])):
        c["signflip_p_holm"] = float(adj)
        # §10.19 fixes the family at the 4 comparisons; with fewer present the adjustment is over those, and says so
        c["holm_family_size"] = len(comparisons)
        c["holm_family_complete"] = len(comparisons) == len(POLICIES) * len(SIGMAS_MM)
    for sigma in sigmas:
        recs = [r for r in records if r["run"] == EXPERT_RUN and float(r["sigma_mm"]) == sigma]
        if recs:
            block = _rate_block(recs)
            expert.append({"sigma_mm": sigma_value(sigma), "success_rate": block["success_rate"],
                           **{k: v for k, v in block.items() if k != "success_rate"}})

    impls = sorted({str(r.get("policy_impl", "unknown")) for r in records})
    per_file: dict[tuple[str, float], int] = {}
    for r in records:
        key = (r["run"], float(r["sigma_mm"]))
        per_file[key] = per_file.get(key, 0) + 1
    expected = [f"{p}_{o}_s{s}" for p in POLICIES for o in OBS_MODES for s in TRAIN_SEEDS] + [EXPERT_RUN]
    missing = [
        result_filename(run, s) for run in expected for s in SIGMAS_MM if (run, float(s)) not in per_file
    ]
    return {
        "generated_at": generated_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": PROTOCOL,
        "conditions": conditions,
        "comparisons": comparisons,
        "expert": expert,
        # extras (not in the docs/PROTOCOL.md §8 example)
        "n_records": len(records),
        "eval_seeds_by_sigma": {
            str(sigma_value(s)): sorted({int(r["eval_seed"]) for r in records if float(r["sigma_mm"]) == s})
            for s in sigmas
        },
        "episodes_per_file": sorted(set(per_file.values())),
        # (run, sigma) files of the full protocol (12 runs + expert, sigma 2 and 4) with no episodes
        "missing_from_protocol": missing,
        # touch/notouch pairs that exist but are not balanced, so no comparison was computed
        "skipped_comparisons": skipped_comparisons,
        "env_fingerprints": sorted({str(r["env_fingerprint"]) for r in records if r.get("env_fingerprint")}),
        "bootstrap": {"n_resamples": n_resamples, "seed": bootstrap_seed},
        "policy_impls": impls,
        "dry_run": any(i not in ("policy_runner", "scripted_expert") for i in impls),
    }
