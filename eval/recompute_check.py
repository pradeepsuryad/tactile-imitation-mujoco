"""Check that every number in ``summary.json`` can be recomputed from the jsonl files.

    python -m eval.recompute_check [--out_dir results] [--require_full]

This module deliberately does **not** reuse ``eval.metrics`` or ``eval.stats``.
It re-reads ``{out_dir}/eval/*.jsonl``, re-derives every summary value with its
own short implementation (and scipy for the Wilson interval and the McNemar
test), and compares against ``{out_dir}/summary.json``. It also checks each
per-episode record for internal consistency and checks that the episodes are
really paired across runs. Exit code 0 means every check passed; otherwise
every mismatch is listed and the exit code is 1.

``--require_full`` additionally asserts the complete protocol of
docs/PROTOCOL.md §8: 8 conditions with n = 150, 4 comparisons and the expert at
both noise levels with n = 50.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Protocol values written out again on purpose (docs/PROTOCOL.md §1 and §8).
CONTROL_HZ = 20
MAX_STEPS = 300
SUCCESS_DEPTH_M = 0.015
FORCE_LIMIT_N = 60.0
EVAL_SEED_BASE = 10_000
FAILURE_MODES = ("none", "no_contact", "stuck_on_surface", "jammed", "timeout_searching", "diverged")
REQUIRED_FIELDS = (
    "run", "policy", "obs", "seed", "sigma_mm", "eval_seed", "success", "steps", "time_s",
    "insertion_depth_m", "peak_wrist_force_n", "force_violation", "contact_made", "failure_mode",
)
TOL = 1e-9
REPO_ROOT = Path(__file__).resolve().parent.parent


class Checker:
    """Collects mismatches instead of stopping at the first one."""

    def __init__(self) -> None:
        self.errors: list[str] = []
        self.n_checked = 0

    def ok(self, cond: bool, msg: str) -> None:
        self.n_checked += 1
        if not cond:
            self.errors.append(msg)

    def close(self, a: Any, b: Any, msg: str) -> None:
        """Numbers equal within ``TOL``; ``None`` only equals ``None``."""
        if a is None or b is None:
            self.ok(a is None and b is None, f"{msg}: {a!r} != {b!r}")
        else:
            self.ok(math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=TOL), f"{msg}: {a!r} != {b!r}")


def expected_failure_mode(r: dict[str, Any]) -> str:
    """The failure-mode rules, restated: success; left the 80 mm radius or NaN;
    never in contact; final depth in [1, 15) mm; contact >= 60% with depth < 1 mm; else timeout."""
    if r["success"]:
        return "none"
    dist = r["max_xy_dist_from_estimate_m"]
    if r["nonfinite"] or dist is None or dist > 0.080:
        return "diverged"
    if not r["contact_made"]:
        return "no_contact"
    # Depth gate: depth counts only over the opening (final xy error <= 21 mm / 2 + 0.5 mm = 11 mm), else 0
    fxy = r.get("final_xy_error_mm")
    depth = r["insertion_depth_m"] if (fxy is not None and fxy <= 11.0 + 1e-9) else 0.0
    if 0.001 <= depth < 0.015:
        return "jammed"
    if r["contact_fraction"] >= 0.60 and depth < 0.001:
        return "stuck_on_surface"
    return "timeout_searching"


def wilson(k: int, n: int) -> tuple[float, float]:
    """Wilson 95% interval from scipy when available, else the closed form."""
    try:
        from scipy.stats import binomtest

        ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
        return (float(ci.low), float(ci.high))
    except ImportError:
        z = 1.959963984540054
        p = k / n
        centre = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value: a two-sided binomial test of ``b`` out of ``b + c`` at 0.5."""
    if b + c == 0:
        return 1.0
    try:
        from scipy.stats import binomtest

        return float(binomtest(b, b + c, 0.5, alternative="two-sided").pvalue)
    except ImportError:
        k = min(b, c)
        return min(1.0, 2.0 * sum(math.comb(b + c, i) for i in range(k + 1)) / 2 ** (b + c))


def bootstrap_ci(diffs: list[float], n_resamples: int, seed: int) -> tuple[float, float]:
    """Percentile bootstrap of the mean over eval seeds (same draw as the summary uses)."""
    d = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_resamples, len(d)))
    means = np.array([d[row].sum() / len(d) for row in idx])
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


Z95 = 1.959963984540054
TIME_LIMIT_S = MAX_STEPS / CONTROL_HZ


def wilson_float(x: float, n: float) -> tuple[float, float]:
    """Wilson 95% interval for a possibly non-integer count ``x`` of ``n`` (exact 0 / 1 at the edges)."""
    p = x / n
    a = 1.0 + Z95 * Z95 / n
    centre = (p + Z95 * Z95 / (2.0 * n)) / a
    half = Z95 * math.sqrt(max(p * (1.0 - p), 0.0) / n + Z95 * Z95 / (4.0 * n * n)) / a
    return (0.0 if x <= 0 else max(0.0, centre - half), 1.0 if x >= n else min(1.0, centre + half))


def clustered_block(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """§10.19 per-condition extras, restated: evaluation seed as the cluster; failures at 15 s."""
    evs = sorted({r["eval_seed"] for r in recs})
    n_tr = len({r["seed"] for r in recs})
    m = [sum(bool(r["success"]) for r in recs if r["eval_seed"] == e) / n_tr for e in evs]
    n, k = len(recs), len(evs)
    p = sum(m) / k
    var_binomial = p * (1.0 - p) / n
    if k < 2 or var_binomial <= 0.0:
        deff, n_eff = None, float(min(k, n))
    else:
        s2 = sum((x - p) ** 2 for x in m) / (k - 1)
        deff = s2 / k / var_binomial
        n_eff = float(min(max(n / deff if deff > 0 else n, k), n))
    capped = sorted(r["steps"] / CONTROL_HZ if r["success"] else TIME_LIMIT_S for r in recs)
    mid = len(capped) // 2
    med = capped[mid] if len(capped) % 2 else 0.5 * (capped[mid - 1] + capped[mid])
    sat = [r.get("n_taxel_saturated_steps") for r in recs]
    sat_rate = None if any(s is None for s in sat) else sum(s > 0 for s in sat) / n
    return {"success_ci95_clustered": list(wilson_float(p * n_eff, n_eff)), "design_effect": deff,
            "n_effective": n_eff, "median_time_s_capped": med, "taxel_saturation_episode_rate": sat_rate}


def signflip_p(v: list[int]) -> float:
    """Exact two-sided sign-flip p-value: full distribution of sum(+-|v_i|) by convolution of count lists."""
    obs, total, dist = abs(sum(v)), 0, [1]
    for a in (abs(int(x)) for x in v):
        new = [0] * (len(dist) + 2 * a)
        for i, w in enumerate(dist):
            if w:
                new[i] += w
                new[i + 2 * a] += w
        dist, total = new, total + a
    return sum(w for i, w in enumerate(dist) if abs(i - total) >= obs) / 2 ** len(v)


def holm(ps: list[float]) -> list[float]:
    """Holm step-down adjusted p-values."""
    out, running = [0.0] * len(ps), 0.0
    for j, i in enumerate(sorted(range(len(ps)), key=lambda i: (ps[i], i))):
        running = max(running, min(1.0, (len(ps) - j) * ps[i]))
        out[i] = running
    return out


def _sha16(paths: list[Path], with_names: bool) -> str:
    import hashlib

    h = hashlib.sha256()
    for path in paths:
        if with_names:
            h.update(path.name.encode("utf-8") + b"\0")
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


def current_fingerprint(impl: str, run: str, runs_dir: Path) -> str | None:
    """Fingerprint of what would produce this file's actions now (same definition as eval.run_all):
    weights + config + pre/post-processor statistics of the checkpoint, or the scripted policy's source."""
    if impl == "policy_runner":
        rd = runs_dir / run
        for cand in (rd / "checkpoints" / "last" / "pretrained_model", rd / "pretrained_model", rd):
            if (cand / "config.json").is_file() and (cand / "model.safetensors").is_file():
                files = [cand / "config.json", cand / "model.safetensors"] + [
                    p for p in cand.iterdir()
                    if p.is_file() and p.name.startswith(("policy_preprocessor", "policy_postprocessor"))]
                return _sha16(sorted(files, key=lambda p: p.name), with_names=True)
        return None
    src = {"scripted_expert": REPO_ROOT / "expert" / "scripted.py", "dummy": REPO_ROOT / "eval" / "dummy_policy.py"}
    return _sha16([src[impl]], with_names=False) if impl in src else None


SUSTAINED_WINDOW = 5      # docs/PROTOCOL.md §10.24: 5 control steps (0.25 s)
TRACE_TOL_N = 1e-3        # the per-step trace is stored rounded to 0.1 mN


def median_of(xs: list[float]) -> float:
    s = sorted(xs)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else 0.5 * (s[mid - 1] + s[mid])


def sustained_from_trace(trace: list[float]) -> float:
    """§10.24 restated: max over steps of the median of the last 5 values (available prefix before step 5)."""
    return max((median_of(trace[max(0, i - SUSTAINED_WINDOW + 1): i + 1]) for i in range(len(trace))), default=0.0)


def sustained_block(recs: list[dict[str, Any]]) -> dict[str, Any]:
    if not recs or any("sustained_peak_wrist_force_n" not in r for r in recs):
        return {"mean_sustained_peak_force_n": None, "force_violation_sustained_rate": None}
    n = len(recs)
    return {"mean_sustained_peak_force_n": sum(r["sustained_peak_wrist_force_n"] for r in recs) / n,
            "force_violation_sustained_rate": sum(bool(r["force_violation_sustained"]) for r in recs) / n}


def check_sustained_record(chk: "Checker", tag: str, r: dict[str, Any]) -> None:
    """Per-episode §10.24 consistency: threshold, bound by the single-step peak, and recomputed from the trace."""
    if "sustained_peak_wrist_force_n" not in r:
        return
    s = r["sustained_peak_wrist_force_n"]
    chk.ok(bool(r.get("force_violation_sustained")) == (s > FORCE_LIMIT_N),
           f"{tag}: force_violation_sustained={r.get('force_violation_sustained')} but sustained peak {s} N")
    chk.ok(0.0 <= s <= r["peak_wrist_force_n"] + 1e-6,
           f"{tag}: sustained peak {s} N is not within [0, peak {r['peak_wrist_force_n']} N]")
    trace = r.get("wrist_force_trace_n")
    chk.ok(trace is not None, f"{tag}: sustained peak recorded without its per-step trace")
    if trace is not None:
        chk.ok(len(trace) <= r["steps"], f"{tag}: force trace has {len(trace)} values for {r['steps']} steps")
        chk.ok(abs(sustained_from_trace(trace) - s) <= TRACE_TOL_N,
               f"{tag}: sustained peak {s} N, trace gives {sustained_from_trace(trace)} N")
        chk.ok(max(trace, default=0.0) <= r["peak_wrist_force_n"] + TRACE_TOL_N,
               f"{tag}: force trace exceeds the episode peak {r['peak_wrist_force_n']} N")


def rate_block(recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    k = sum(bool(r["success"]) for r in recs)
    times = sorted(r["steps"] / CONTROL_HZ for r in recs if r["success"])
    if times:
        mid = len(times) // 2
        median = times[mid] if len(times) % 2 else 0.5 * (times[mid - 1] + times[mid])
    else:
        median = None
    modes = {m: 0 for m in FAILURE_MODES if m != "none"}
    for r in recs:
        if not r["success"] and r["failure_mode"] in modes:
            modes[r["failure_mode"]] += 1
    return {
        "success_rate": k / n,
        "success_ci95": list(wilson(k, n)),
        "n_episodes": n,
        "median_time_s_success": median,
        "mean_peak_force_n": sum(r["peak_wrist_force_n"] for r in recs) / n,
        "force_violation_rate": sum(bool(r["force_violation"]) for r in recs) / n,
        "failure_modes": modes,
        **sustained_block(recs),
    }


def compare_block(chk: Checker, label: str, got: dict[str, Any], want: dict[str, Any]) -> None:
    for key in ("mean_sustained_peak_force_n", "force_violation_sustained_rate"):  # §10.24
        chk.ok(key in got, f"{label}: missing §10.24 field {key}")
    for key in ("success_rate", "median_time_s_success", "mean_peak_force_n", "force_violation_rate",
                "mean_sustained_peak_force_n", "force_violation_sustained_rate"):
        chk.close(got.get(key), want[key], f"{label} {key}")
    chk.ok(got.get("n_episodes") == want["n_episodes"], f"{label} n_episodes: {got.get('n_episodes')} != {want['n_episodes']}")
    for i in (0, 1):
        chk.close(got["success_ci95"][i], want["success_ci95"][i], f"{label} success_ci95[{i}]")
    chk.ok(got.get("failure_modes") == want["failure_modes"],
           f"{label} failure_modes: {got.get('failure_modes')} != {want['failure_modes']}")


def check(out_dir: Path, require_full: bool = False, runs_dir: Path | None = None) -> Checker:
    """Recompute everything; with ``runs_dir`` also refuse files whose policy fingerprint differs
    from the checkpoint (or scripted source) on disk now (EVAL-1). The CLI always passes it."""
    chk = Checker()
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    files = sorted((out_dir / "eval").glob("*.jsonl"))
    chk.ok(len(files) > 0, f"no jsonl files in {out_dir / 'eval'}")

    # ---- per-episode records ------------------------------------------------
    records: list[dict[str, Any]] = []
    seeds_by_sigma: dict[float, dict[str, list[int]]] = {}
    for path in files:
        recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        chk.ok(len(recs) > 0, f"{path.name}: empty file")
        for r in recs:
            tag = f"{path.name} eval_seed={r.get('eval_seed')}"
            missing = [f for f in REQUIRED_FIELDS if f not in r]
            chk.ok(not missing, f"{tag}: missing fields {missing}")
            if missing:
                continue
            sig = r["sigma_mm"]
            sig_tag = str(int(sig)) if float(sig).is_integer() else str(sig)
            chk.ok(path.name == f"{r['run']}_sigma{sig_tag}.jsonl", f"{tag}: record does not belong in this file")
            if r["run"] == "expert":
                chk.ok(r["policy"] == "expert", f"{tag}: expert record with policy {r['policy']!r}")
            else:
                chk.ok(r["run"] == f"{r['policy']}_{r['obs']}_s{r['seed']}", f"{tag}: run name and policy/obs/seed disagree")
            chk.close(r["time_s"], r["steps"] / CONTROL_HZ, f"{tag}: time_s != steps / {CONTROL_HZ}")
            chk.ok(0 <= r["steps"] <= MAX_STEPS, f"{tag}: steps {r['steps']} outside 0..{MAX_STEPS}")
            chk.ok(r["failure_mode"] in FAILURE_MODES, f"{tag}: unknown failure mode {r['failure_mode']!r}")
            chk.ok((r["failure_mode"] == "none") == bool(r["success"]), f"{tag}: success and failure_mode disagree")
            chk.ok(r["failure_mode"] == expected_failure_mode(r),
                   f"{tag}: failure_mode {r['failure_mode']!r}, rules give {expected_failure_mode(r)!r}")
            if r["success"]:
                chk.ok(r["insertion_depth_m"] >= SUCCESS_DEPTH_M - 1e-6,
                       f"{tag}: success with depth {r['insertion_depth_m']} below {SUCCESS_DEPTH_M}")
            chk.ok(bool(r["force_violation"]) == (r["peak_wrist_force_n"] > FORCE_LIMIT_N),
                   f"{tag}: force_violation={r['force_violation']} but peak force {r['peak_wrist_force_n']} N")
            check_sustained_record(chk, tag, r)
        seeds = sorted(r["eval_seed"] for r in recs)
        chk.ok(seeds == [EVAL_SEED_BASE + i for i in range(len(seeds))],
               f"{path.name}: eval seeds are not {EVAL_SEED_BASE}..{EVAL_SEED_BASE + len(seeds) - 1} exactly once each")
        if recs:
            seeds_by_sigma.setdefault(float(recs[0]["sigma_mm"]), {})[path.name] = seeds
        chk.ok(len({(r.get("policy_impl"), r.get("policy_fingerprint")) for r in recs}) <= 1,
               f"{path.name}: episodes come from more than one policy implementation or checkpoint")
        if runs_dir is not None and recs:  # EVAL-1: refuse a file produced by another checkpoint
            want_fp = current_fingerprint(str(recs[0].get("policy_impl")), str(recs[0].get("run")), runs_dir)
            got_fp = recs[0].get("policy_fingerprint")
            chk.ok(got_fp is not None and got_fp == want_fp,
                   f"{path.name}: REFUSED, policy fingerprint {got_fp} does not match the current checkpoint "
                   f"{want_fp} ({recs[0].get('policy_impl')}, runs_dir={runs_dir}); re-evaluate this file")
        records.extend(recs)
    # every episode must have run on the same simulator and controller sources
    env_fps = sorted({str(r.get("env_fingerprint")) for r in records})
    chk.ok(len(env_fps) <= 1, f"episodes ran on different simulator sources: env fingerprints {env_fps}")
    if any("missing fields" in e for e in chk.errors):
        chk.n_records = len(records)  # type: ignore[attr-defined]
        return chk  # malformed records: nothing further can be recomputed

    # ---- pairing: same eval seeds and same episode difficulty for every run ---
    for sigma, by_file in seeds_by_sigma.items():
        ref = next(iter(by_file.values()))
        for name, seeds in by_file.items():
            chk.ok(seeds == ref, f"sigma={sigma}: {name} uses a different eval-seed list")
        err_by_seed: dict[int, float] = {}
        for r in records:
            if float(r["sigma_mm"]) != sigma or r.get("estimate_error_mm") is None:
                continue
            first = err_by_seed.setdefault(r["eval_seed"], r["estimate_error_mm"])
            chk.ok(abs(first - r["estimate_error_mm"]) < 1e-9,
                   f"sigma={sigma} eval_seed={r['eval_seed']}: runs saw different hole estimates "
                   f"({first} vs {r['estimate_error_mm']} mm error, run {r['run']})")

    # ---- results/ must hold real pipeline outputs only ------------------------
    impls = sorted({str(r.get("policy_impl", "unknown")) for r in records})
    results_dir = (REPO_ROOT / "results").resolve()
    if out_dir.resolve() == results_dir or results_dir in out_dir.resolve().parents:
        chk.ok(set(impls) <= {"policy_runner", "scripted_expert"}, f"results/ contains non-pipeline records: {impls}")
        chk.ok(summary.get("dry_run") is False, "results/summary.json is marked as a dry run")

    # ---- summary: conditions ---------------------------------------------------
    chk.ok(summary.get("protocol") == "CONTRACTS v1", f"protocol is {summary.get('protocol')!r}")
    chk.ok(summary.get("n_records") == len(records), f"n_records {summary.get('n_records')} != {len(records)}")
    sigmas = sorted({float(r["sigma_mm"]) for r in records})
    want_conditions = {}
    for r in records:
        if r["run"] != "expert":
            want_conditions.setdefault((r["policy"], r["obs"], float(r["sigma_mm"])), []).append(r)
    got_conditions = {(c["policy"], c["obs"], float(c["sigma_mm"])): c for c in summary["conditions"]}
    chk.ok(len(got_conditions) == len(summary["conditions"]), "duplicate conditions in the summary")
    chk.ok(set(got_conditions) == set(want_conditions),
           f"conditions differ: summary {sorted(got_conditions)} vs jsonl {sorted(want_conditions)}")
    for key in sorted(set(got_conditions) & set(want_conditions)):
        got, recs = got_conditions[key], want_conditions[key]
        label = f"condition {key}"
        compare_block(chk, label, got, rate_block(recs))
        train_seeds = sorted({r["seed"] for r in recs})
        per_seed = [
            sum(bool(r["success"]) for r in recs if r["seed"] == s) / sum(1 for r in recs if r["seed"] == s)
            for s in train_seeds
        ]
        chk.ok(len(got["per_seed_success"]) == len(per_seed), f"{label} per_seed_success length")
        for a, b in zip(got["per_seed_success"], per_seed):
            chk.close(a, b, f"{label} per_seed_success")
        want_x = clustered_block(recs)  # §10.19
        for key_x in ("design_effect", "n_effective", "median_time_s_capped", "taxel_saturation_episode_rate"):
            chk.ok(key_x in got, f"{label}: missing §10.19 field {key_x}")
            chk.close(got.get(key_x), want_x[key_x], f"{label} {key_x}")
        for i in (0, 1):
            chk.close((got.get("success_ci95_clustered") or [None, None])[i], want_x["success_ci95_clustered"][i],
                      f"{label} success_ci95_clustered[{i}]")

    # ---- summary: touch-minus-notouch comparisons ---------------------------------
    n_res, b_seed = summary["bootstrap"]["n_resamples"], summary["bootstrap"]["seed"]
    chk.ok(n_res == 10_000 and b_seed == 0, f"bootstrap settings are {summary['bootstrap']}, protocol says 10000 resamples, seed 0")
    both_arms = {
        (p, s) for (p, o, s) in want_conditions
        if (p, "touch", s) in want_conditions and (p, "notouch", s) in want_conditions
    }

    def seeds_of(policy: str, obs: str, sigma: float) -> list[int]:
        return sorted({r["seed"] for r in want_conditions[(policy, obs, sigma)]})

    def evals_of(policy: str, obs: str, sigma: float) -> list[int]:
        return sorted({r["eval_seed"] for r in want_conditions[(policy, obs, sigma)]})

    # EVAL-2: a comparison is only valid when both arms have the same training seeds and eval seeds.
    want_cmp = {(p, s) for (p, s) in both_arms if seeds_of(p, "touch", s) == seeds_of(p, "notouch", s)
                and evals_of(p, "touch", s) == evals_of(p, "notouch", s)}
    got_cmp = {(c["policy"], float(c["sigma_mm"])): c for c in summary["comparisons"]}
    chk.ok(set(got_cmp) == want_cmp, f"comparisons differ: summary {sorted(got_cmp)} vs jsonl {sorted(want_cmp)}")
    got_skipped = {(c["policy"], float(c["sigma_mm"])) for c in summary.get("skipped_comparisons", [])}
    chk.ok(got_skipped == both_arms - want_cmp,
           f"skipped (unbalanced) comparisons differ: summary {sorted(got_skipped)} vs jsonl {sorted(both_arms - want_cmp)}")
    for policy, sigma in sorted(set(got_cmp) & want_cmp):
        got = got_cmp[(policy, sigma)]
        label = f"comparison ({policy}, sigma={sigma})"
        touch, notouch = want_conditions[(policy, "touch", sigma)], want_conditions[(policy, "notouch", sigma)]
        rate_t = sum(bool(r["success"]) for r in touch) / len(touch)
        rate_n = sum(bool(r["success"]) for r in notouch) / len(notouch)
        chk.close(got["touch_minus_notouch"], rate_t - rate_n, f"{label} touch_minus_notouch")
        eval_seed_list = sorted({r["eval_seed"] for r in touch})
        diffs = []
        for e in eval_seed_list:
            t = [bool(r["success"]) for r in touch if r["eval_seed"] == e]
            n = [bool(r["success"]) for r in notouch if r["eval_seed"] == e]
            diffs.append(sum(t) / len(t) - sum(n) / len(n))
        lo, hi = bootstrap_ci(diffs, n_res, b_seed)
        chk.close(got["paired_bootstrap_ci95"][0], lo, f"{label} paired_bootstrap_ci95[0]")
        chk.close(got["paired_bootstrap_ci95"][1], hi, f"{label} paired_bootstrap_ci95[1]")
        t_map = {(r["seed"], r["eval_seed"]): bool(r["success"]) for r in touch}
        n_map = {(r["seed"], r["eval_seed"]): bool(r["success"]) for r in notouch}
        pairs = sorted(set(t_map) & set(n_map))
        b = sum(1 for k in pairs if t_map[k] and not n_map[k])
        c = sum(1 for k in pairs if n_map[k] and not t_map[k])
        chk.ok(len(pairs) == len(t_map) == len(n_map), f"{label}: not every episode has a partner in the other arm")
        chk.close(got["mcnemar_p"], mcnemar_p(b, c), f"{label} mcnemar_p")
        chk.ok(got.get("n_pairs") == len(pairs), f"{label} n_pairs {got.get('n_pairs')} != {len(pairs)}")
        # §10.19: sign-flip on per-eval-seed integer differences, per-seed rates, overlap
        v = [sum(bool(r["success"]) for r in touch if r["eval_seed"] == e)
             - sum(bool(r["success"]) for r in notouch if r["eval_seed"] == e) for e in eval_seed_list]
        chk.close(got.get("signflip_p"), signflip_p(v), f"{label} signflip_p")
        tr = seeds_of(policy, "touch", sigma)
        pst = [sum(bool(r["success"]) for r in touch if r["seed"] == s) / sum(1 for r in touch if r["seed"] == s) for s in tr]
        psn = [sum(bool(r["success"]) for r in notouch if r["seed"] == s) / sum(1 for r in notouch if r["seed"] == s) for s in tr]
        for name_x, want_l in (("per_seed_touch", pst), ("per_seed_notouch", psn)):
            got_l = got.get(name_x) or []
            chk.ok(len(got_l) == len(want_l), f"{label} {name_x} length")
            for a, b in zip(got_l, want_l):
                chk.close(a, b, f"{label} {name_x}")
        overlap = not (min(pst) > max(psn) or min(psn) > max(pst))
        chk.ok(got.get("seed_ranges_overlap") is overlap, f"{label} seed_ranges_overlap {got.get('seed_ranges_overlap')} != {overlap}")
    cmp_keys = [(c["policy"], float(c["sigma_mm"])) for c in summary["comparisons"]]
    if cmp_keys and all(c.get("signflip_p") is not None for c in summary["comparisons"]):
        want_holm = holm([float(c["signflip_p"]) for c in summary["comparisons"]])
        for c, h in zip(summary["comparisons"], want_holm):
            chk.close(c.get("signflip_p_holm"), h, f"comparison ({c['policy']}, sigma={c['sigma_mm']}) signflip_p_holm")
            chk.ok(c.get("holm_family_size") == len(cmp_keys) and c.get("holm_family_complete") is (len(cmp_keys) == 4),
                   f"comparison ({c['policy']}, sigma={c['sigma_mm']}) holm_family_size/complete "
                   f"{c.get('holm_family_size')}/{c.get('holm_family_complete')} != {len(cmp_keys)}/{len(cmp_keys) == 4}")

    # ---- summary: expert reference ---------------------------------------------------
    want_expert = {s: [r for r in records if r["run"] == "expert" and float(r["sigma_mm"]) == s] for s in sigmas}
    want_expert = {s: recs for s, recs in want_expert.items() if recs}
    got_expert = {float(e["sigma_mm"]): e for e in summary["expert"]}
    chk.ok(set(got_expert) == set(want_expert), f"expert entries differ: {sorted(got_expert)} vs {sorted(want_expert)}")
    for s in sorted(set(got_expert) & set(want_expert)):
        compare_block(chk, f"expert sigma={s}", got_expert[s], rate_block(want_expert[s]))

    # ---- optional: the complete protocol ------------------------------------------------
    if require_full:
        full = {(p, o, s) for p in ("act", "diffusion") for o in ("touch", "notouch") for s in (2.0, 4.0)}
        chk.ok(set(got_conditions) == full, f"expected the 8 conditions, found {sorted(got_conditions)}")
        for key, c in got_conditions.items():
            chk.ok(c["n_episodes"] == 150, f"condition {key}: n_episodes {c['n_episodes']} != 150")
            chk.ok(len(c["per_seed_success"]) == 3, f"condition {key}: {len(c['per_seed_success'])} training seeds, expected 3")
        chk.ok(len(got_cmp) == 4, f"expected 4 comparisons, found {len(got_cmp)}")
        chk.ok(set(got_expert) == {2.0, 4.0}, f"expected the expert at sigma 2 and 4, found {sorted(got_expert)}")
        for s, e in got_expert.items():
            chk.ok(e["n_episodes"] == 50, f"expert sigma={s}: n_episodes {e['n_episodes']} != 50")
        chk.ok(summary.get("missing_from_protocol") == [], f"missing files: {summary.get('missing_from_protocol')}")
    chk.n_records = len(records)  # type: ignore[attr-defined]
    return chk


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out_dir", type=str, default="results", help="folder holding eval/*.jsonl and summary.json")
    p.add_argument("--require_full", action="store_true", help="also assert the complete docs/PROTOCOL.md §8 protocol")
    p.add_argument("--runs_dir", type=str, default=None,
                   help="where the evaluated checkpoints live (default: the runs_dir run_all recorded in "
                        "summary.json, else runs/); every file's policy fingerprint must match them")
    p.add_argument("--no_checkpoints", action="store_true",
                   help="for a copy of the repository without the trained checkpoints: recompute every number, "
                        "but do not compare policy fingerprints with checkpoints on disk")
    args = p.parse_args(argv)
    runs_dir = args.runs_dir
    if runs_dir is None:  # use the runs folder that run_all recorded
        try:
            runs_dir = json.loads((Path(args.out_dir) / "summary.json").read_text(encoding="utf-8")).get("runs_dir")
        except (OSError, json.JSONDecodeError):
            runs_dir = None
        runs_dir = runs_dir or "runs"
    if args.no_checkpoints:
        print("recompute_check: --no_checkpoints, policy fingerprints are NOT compared with checkpoints on disk")
    else:
        print(f"recompute_check: checkpoint fingerprints checked against runs_dir={runs_dir}")
    chk = check(Path(args.out_dir), require_full=args.require_full,
                runs_dir=None if args.no_checkpoints else Path(runs_dir))
    if chk.errors:
        print(f"recompute_check: FAILED, {len(chk.errors)} of {chk.n_checked} checks", file=sys.stderr)
        for e in chk.errors[:200]:
            print("  - " + e, file=sys.stderr)
        return 1
    print(f"recompute_check: OK, {chk.n_checked} checks on {chk.n_records} episode records "  # type: ignore[attr-defined]
          f"in {args.out_dir} (full protocol {'required' if args.require_full else 'not required'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
