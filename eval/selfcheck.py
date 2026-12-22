"""Known-value checks for the evaluation statistics and failure-mode rules.

    python -m eval.selfcheck

Runs in a few seconds without the simulator. It checks ``eval.stats`` against
textbook values and scipy, the failure-mode rules against a table of cases,
and ``eval.metrics.summarize`` against a hand-computed example; it then
confirms that ``eval.recompute_check`` accepts that example and rejects a
tampered copy. The unit tests in ``tests/`` cover the same ground; this is the
quick command-line version.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

from eval import metrics, recompute_check, stats
from eval.protocol import result_filename


def check_wilson() -> int:
    z2 = stats.Z95 ** 2
    cases = {  # published values to four decimals; the edge cases have closed forms
        (0, 10): (0.0, z2 / (10 + z2)),
        (10, 10): (10 / (10 + z2), 1.0),
        (5, 10): (0.2366, 0.7634),
        (1, 10): (0.0179, 0.4042),
    }
    for (k, n), (lo, hi) in cases.items():
        got = stats.wilson_ci(k, n)
        assert got is not None
        assert abs(got[0] - lo) < 5e-5 and abs(got[1] - hi) < 5e-5, ((k, n), got, (lo, hi))
    assert stats.wilson_ci(0, 0) is None
    from scipy.stats import binomtest

    n_cmp = 0
    for n in (1, 7, 50, 150, 1000):
        for k in sorted({0, 1, n // 3, n // 2, n - 1, n}):
            ref = binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
            got = stats.wilson_ci(k, n)
            assert got is not None
            assert abs(got[0] - ref.low) < 1e-12 and abs(got[1] - ref.high) < 1e-12, ((k, n), got, ref)
            n_cmp += 1
    return len(cases) + n_cmp


def check_mcnemar() -> int:
    cases = {(1, 9): 22 / 1024, (9, 1): 22 / 1024, (0, 5): 0.0625, (2, 8): 112 / 1024, (3, 3): 1.0, (0, 0): 1.0,
             (9, 0): 2 / 512}
    for (b, c), p in cases.items():
        assert abs(stats.mcnemar_exact(b, c) - p) < 1e-15, ((b, c), stats.mcnemar_exact(b, c), p)
    from scipy.stats import binomtest

    n_cmp = 0
    for b in range(0, 25, 3):
        for c in range(0, 25, 4):
            if b + c == 0:
                continue
            ref = binomtest(b, b + c, 0.5).pvalue
            assert abs(stats.mcnemar_exact(b, c) - ref) < 1e-12, ((b, c), stats.mcnemar_exact(b, c), ref)
            n_cmp += 1
    assert stats.mcnemar_counts([1, 1, 0, 0, 1], [1, 0, 1, 0, 0]) == (2, 1)
    return len(cases) + n_cmp


def check_bootstrap() -> int:
    from scipy.stats import binom

    # a constant difference has a zero-width interval
    assert stats.paired_bootstrap_ci([0.25] * 50) == (0.25, 0.25)
    assert stats.paired_bootstrap_ci([]) is None
    # deterministic for a seed; a different seed gives a (slightly) different interval
    rng = np.random.default_rng(123)
    d = rng.normal(0.1, 0.5, size=200)
    a, b = stats.paired_bootstrap_ci(d), stats.paired_bootstrap_ci(d)
    assert a == b and a != stats.paired_bootstrap_ci(d, seed=1)
    # close to the normal-theory interval for a large sample
    se = d.std(ddof=1) / math.sqrt(len(d))
    assert abs(a[0] - (d.mean() - 1.96 * se)) < 0.15 * se and abs(a[1] - (d.mean() + 1.96 * se)) < 0.15 * se, a
    # negating the differences mirrors the interval exactly
    neg = stats.paired_bootstrap_ci(-d)
    assert abs(neg[0] + a[1]) < 1e-12 and abs(neg[1] + a[0]) < 1e-12
    # for 0/1 differences the resampled sum is Binomial(n, k/n): compare with exact quantiles
    n_cmp = 0
    for n, k in ((50, 15), (50, 40), (20, 3)):
        x = np.array([1.0] * k + [0.0] * (n - k))
        lo, hi = stats.paired_bootstrap_ci(x)
        q_lo, q_hi = binom.ppf(0.025, n, k / n) / n, binom.ppf(0.975, n, k / n) / n
        assert abs(lo - q_lo) <= 1.0 / n + 1e-12 and abs(hi - q_hi) <= 1.0 / n + 1e-12, ((n, k), (lo, hi), (q_lo, q_hi))
        n_cmp += 1
    return 6 + n_cmp


def check_failure_modes() -> int:
    f = metrics.classify_failure
    table = [
        # success, contact_made, contact_fraction, depth_m, max_dist_m, nonfinite -> label
        ((True, True, 0.9, 0.016, 0.200, False), "none"),            # success wins over everything
        ((False, False, 0.0, -0.030, 0.010, False), "no_contact"),
        ((False, True, 0.60, 0.0009, 0.010, False), "stuck_on_surface"),
        ((False, True, 0.59, 0.0009, 0.010, False), "timeout_searching"),
        ((False, True, 0.90, 0.0010, 0.010, False), "jammed"),       # 1 mm is the lower edge of jammed
        ((False, True, 0.10, 0.0149, 0.010, False), "jammed"),
        ((False, True, 0.90, -0.002, 0.010, False), "stuck_on_surface"),
        ((False, True, 0.20, 0.0, 0.079, False), "timeout_searching"),
        ((False, True, 0.90, 0.0, 0.0801, False), "diverged"),
        ((False, False, 0.0, 0.0, 0.0801, False), "diverged"),       # diverged before no_contact
        ((False, True, 0.90, 0.005, 0.010, True), "diverged"),       # NaN
        ((False, True, 0.90, 0.005, float("inf"), False), "diverged"),
        # depth gate (7th argument: final xy error from the true hole, m; over the opening if <= 11 mm)
        ((False, True, 0.90, 0.035, 0.030, False, 0.020), "stuck_on_surface"),  # pressed on the table beside the fixture
        ((False, True, 0.30, 0.035, 0.030, False, 0.020), "timeout_searching"),
        ((False, True, 0.30, 0.005, 0.030, False, 0.020), "timeout_searching"),  # never jammed beside the fixture
        ((False, True, 0.30, 0.005, 0.030, False, 0.0109), "jammed"),            # 10.9 mm is still over the opening
        ((False, True, 0.30, 0.005, 0.030, False, None), "timeout_searching"),   # unmeasured = not over the opening
        ((False, True, 0.90, 0.035, 0.0801, False, 0.090), "diverged"),          # beside and far from the estimate
    ]
    for args, want in table:
        assert f(*args) == want, (args, f(*args), want)
    return len(table)


def _synthetic_records() -> list[dict]:
    """A tiny hand-computable evaluation: one policy, one sigma, 3 training seeds, 10 eval seeds.

    touch succeeds on eval-seed indices 0..7 (rate 0.8), notouch on 0..4 (rate 0.5), the expert on all.
    """
    recs = []
    for obs, n_ok in (("touch", 8), ("notouch", 5)):
        for seed in (0, 1, 2):
            for i in range(10):
                ok = i < n_ok
                rec = {
                    "run": f"act_{obs}_s{seed}", "policy": "act", "obs": obs, "seed": seed, "sigma_mm": 2,
                    "eval_seed": 10_000 + i, "success": ok, "steps": 100 + i if ok else 300,
                    "time_s": (100 + i) / 20 if ok else 15.0,
                    "insertion_depth_m": 0.016 if ok else 0.0, "peak_wrist_force_n": 10.0 + i,
                    "force_violation": False, "contact_made": True, "contact_fraction": 0.7,
                    "max_xy_dist_from_estimate_m": 0.01, "nonfinite": False, "estimate_error_mm": 1.0 + i,
                    "policy_impl": "synthetic",
                }
                rec["failure_mode"] = metrics.classify_record(rec)
                recs.append(rec)
    for i in range(10):
        rec = {
            "run": "expert", "policy": "expert", "obs": "touch", "seed": None, "sigma_mm": 2,
            "eval_seed": 10_000 + i, "success": True, "steps": 80, "time_s": 4.0, "insertion_depth_m": 0.016,
            "peak_wrist_force_n": 8.0, "force_violation": False, "contact_made": True, "contact_fraction": 0.5,
            "max_xy_dist_from_estimate_m": 0.01, "nonfinite": False, "estimate_error_mm": 1.0 + i,
            "policy_impl": "synthetic",
        }
        rec["failure_mode"] = metrics.classify_record(rec)
        recs.append(rec)
    return recs


def check_summary_and_recompute() -> int:
    recs = _synthetic_records()
    s = metrics.summarize(recs)
    cond = {(c["policy"], c["obs"]): c for c in s["conditions"]}
    t, n = cond[("act", "touch")], cond[("act", "notouch")]
    assert t["n_episodes"] == 30 and n["n_episodes"] == 30
    assert abs(t["success_rate"] - 0.8) < 1e-15 and abs(n["success_rate"] - 0.5) < 1e-15
    assert t["per_seed_success"] == [0.8, 0.8, 0.8] and n["per_seed_success"] == [0.5, 0.5, 0.5]
    assert abs(t["median_time_s_success"] - (100 + 3.5) / 20) < 1e-12          # steps 100..107, three times
    assert abs(t["mean_peak_force_n"] - 14.5) < 1e-12 and t["force_violation_rate"] == 0.0
    assert t["failure_modes"]["stuck_on_surface"] == 6 and sum(t["failure_modes"].values()) == 6
    assert n["failure_modes"]["stuck_on_surface"] == 15
    w = stats.wilson_ci(24, 30)
    assert t["success_ci95"] == [w[0], w[1]]
    (cmp_,) = s["comparisons"]
    assert abs(cmp_["touch_minus_notouch"] - 0.3) < 1e-12
    assert cmp_["n_pairs"] == 30 and cmp_["touch_only_success"] == 9 and cmp_["notouch_only_success"] == 0
    assert abs(cmp_["mcnemar_p"] - 2 / 512) < 1e-15
    lo, hi = cmp_["paired_bootstrap_ci95"]
    assert 0.0 <= lo < 0.3 < hi <= 0.6 + 1e-12, (lo, hi)                     # Binomial(10, 0.3)/10 quantiles: 0.0, 0.6
    (exp,) = s["expert"]
    assert exp["success_rate"] == 1.0 and exp["n_episodes"] == 10
    assert s["dry_run"] is True and len(s["missing_from_protocol"]) == 26 - 7
    assert cmp_["train_seeds"] == [0, 1, 2] and s["skipped_comparisons"] == []
    # an unbalanced comparison (notouch seed 2 missing) is not computed, and is listed as skipped
    unbalanced = metrics.summarize([r for r in recs if r["run"] != "act_notouch_s2"])
    assert unbalanced["comparisons"] == [] and len(unbalanced["skipped_comparisons"]) == 1

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "eval").mkdir()
        by_file: dict[str, list[dict]] = {}
        for r in recs:
            by_file.setdefault(result_filename(r["run"], r["sigma_mm"]), []).append(r)
        for name, rs in by_file.items():
            (out / "eval" / name).write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")
        (out / "summary.json").write_text(json.dumps(s), encoding="utf-8")
        chk = recompute_check.check(out)
        assert not chk.errors, chk.errors
        n_checks = chk.n_checked
        # tampering with any reported number must be caught
        for path, value in ((("conditions", 0, "success_rate"), 0.81), (("comparisons", 0, "mcnemar_p"), 0.05),
                            (("comparisons", 0, "paired_bootstrap_ci95", 0), 0.11), (("expert", 0, "success_rate"), 0.9)):
            bad = json.loads(json.dumps(s))
            node = bad
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            (out / "summary.json").write_text(json.dumps(bad), encoding="utf-8")
            assert recompute_check.check(out).errors, f"tampered {path} was not detected"
        # an edited episode record must be caught too
        (out / "summary.json").write_text(json.dumps(s), encoding="utf-8")
        name = result_filename("act_notouch_s1", 2)
        rs = [dict(r) for r in by_file[name]]
        rs[9]["success"], rs[9]["failure_mode"] = True, "none"
        (out / "eval" / name).write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")
        assert recompute_check.check(out).errors, "edited episode record was not detected"
    return n_checks


def main() -> int:
    for name, fn in (("wilson", check_wilson), ("mcnemar", check_mcnemar), ("bootstrap", check_bootstrap),
                     ("failure_modes", check_failure_modes), ("summary+recompute", check_summary_and_recompute)):
        print(f"selfcheck {name}: OK ({fn()} cases)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
