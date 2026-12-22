"""Additional summary statistics (docs/PROTOCOL.md §10.19) against a hand computation on a small fixture.

Fixture: 2 policies x 2 observation modes x 2 sigmas x 3 training seeds x 5 evaluation seeds.
Every training seed gives the same outcome on a given evaluation seed, so the per-evaluation-seed
differences are exactly -1, 0 or +1 and the exact sign-flip p-values are the same whether zero
differences are kept or dropped:
  act sigma 2:       +1 +1 +1 +1 +1  -> p = 2/32  = 0.0625
  act sigma 4:        0  0  0  0  0  -> p = 1
  diffusion sigma 2: +1 +1 +1 +1  0  -> p = 4/32  = 0.125
  diffusion sigma 4: +1 +1 +1 -1 +1  -> p = 12/32 = 0.375
Holm over the 4 comparisons: 0.25, 1.0, 0.375, 0.75.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.helpers import require, wilson_reference

EVAL_SEEDS = [10_000 + i for i in range(5)]
TRAIN_SEEDS = [0, 1, 2]
# (policy, sigma) -> (touch successes per eval seed, notouch successes per eval seed)
OUTCOMES = {
    ("act", 2.0): ([1, 1, 1, 1, 1], [0, 0, 0, 0, 0]),
    ("act", 4.0): ([1, 1, 1, 0, 0], [1, 1, 1, 0, 0]),
    ("diffusion", 2.0): ([1, 1, 1, 1, 0], [0, 0, 0, 0, 0]),
    ("diffusion", 4.0): ([1, 1, 1, 0, 1], [0, 0, 0, 1, 0]),
}
SIGNFLIP_P = {("act", 2.0): 2 / 32, ("act", 4.0): 1.0, ("diffusion", 2.0): 4 / 32, ("diffusion", 4.0): 12 / 32}
HOLM_P = {("act", 2.0): 0.25, ("act", 4.0): 1.0, ("diffusion", 2.0): 0.375, ("diffusion", 4.0): 0.75}
CONDITION_FIELDS = ("success_ci95_clustered", "design_effect", "n_effective", "median_time_s_capped")
COMPARISON_FIELDS = ("signflip_p", "signflip_p_holm", "per_seed_touch", "per_seed_notouch", "seed_ranges_overlap")


def _records() -> list[dict]:
    recs = []
    for (policy, sigma), arms in OUTCOMES.items():
        for obs, outcome in zip(("touch", "notouch"), arms):
            for seed in TRAIN_SEEDS:
                run = f"{policy}_{obs}_s{seed}"
                for i, eval_seed in enumerate(EVAL_SEEDS):
                    success = bool(outcome[i])
                    steps = 100 + 10 * i + seed if success else 300
                    recs.append({
                        "run": run, "policy": policy, "obs": obs, "seed": seed, "sigma_mm": sigma,
                        "eval_seed": eval_seed, "success": success, "steps": steps, "time_s": steps / 20,
                        "insertion_depth_m": 0.02 if success else 0.0, "peak_wrist_force_n": 30.0,
                        "force_violation": False, "contact_made": True,
                        "failure_mode": "none" if success else "timeout_searching",
                    })
    return recs


@pytest.fixture(scope="module")
def summary() -> dict:
    metrics = require("eval.metrics")
    if not callable(getattr(metrics, "summarize", None)):
        pytest.skip("eval/metrics.py has no summarize()")
    out = metrics.summarize(_records(), n_resamples=200)
    missing_c = [f for f in CONDITION_FIELDS if f not in out["conditions"][0]]
    missing_k = [f for f in COMPARISON_FIELDS if f not in out["comparisons"][0]]
    if missing_c or missing_k:
        pytest.skip(f"eval/metrics.py does not emit the docs/PROTOCOL.md §10.19 fields yet: {missing_c + missing_k}")
    return out


def _condition(summary: dict, policy: str, obs: str, sigma: float) -> dict:
    return next(c for c in summary["conditions"]
                if c["policy"] == policy and c["obs"] == obs and float(c["sigma_mm"]) == sigma)


def _comparison(summary: dict, policy: str, sigma: float) -> dict:
    return next(c for c in summary["comparisons"] if c["policy"] == policy and float(c["sigma_mm"]) == sigma)


def test_every_section8_field_is_kept(summary):
    for c in summary["conditions"]:
        for f in ("success_rate", "success_ci95", "n_episodes", "per_seed_success", "median_time_s_success",
                  "mean_peak_force_n", "force_violation_rate", "failure_modes"):
            assert f in c, f"condition lost §8 field {f}"
    for k in summary["comparisons"]:
        for f in ("touch_minus_notouch", "paired_bootstrap_ci95", "mcnemar_p"):
            assert f in k, f"comparison lost §8 field {f}"


def test_median_time_capped_counts_failures_as_15_s(summary):
    recs = _records()
    for (policy, sigma) in OUTCOMES:
        for obs in ("touch", "notouch"):
            rs = [r for r in recs if r["policy"] == policy and r["obs"] == obs and r["sigma_mm"] == sigma]
            expected = float(np.median([r["time_s"] if r["success"] else 15.0 for r in rs]))
            got = _condition(summary, policy, obs, sigma)["median_time_s_capped"]
            assert got == pytest.approx(expected), f"{policy} {obs} sigma {sigma}: {got} != {expected}"


def test_signflip_p_and_holm(summary):
    for key in OUTCOMES:
        comp = _comparison(summary, *key)
        assert comp["signflip_p"] == pytest.approx(SIGNFLIP_P[key]), f"{key}: signflip_p {comp['signflip_p']}"
        assert comp["signflip_p_holm"] == pytest.approx(HOLM_P[key]), f"{key}: holm {comp['signflip_p_holm']}"


def test_per_seed_arms_and_overlap(summary):
    for (policy, sigma), (touch, notouch) in OUTCOMES.items():
        comp = _comparison(summary, policy, sigma)
        t_rate, n_rate = sum(touch) / 5, sum(notouch) / 5
        assert comp["per_seed_touch"] == pytest.approx([t_rate] * 3)
        assert comp["per_seed_notouch"] == pytest.approx([n_rate] * 3)
        overlap = max(min(comp["per_seed_touch"]), min(comp["per_seed_notouch"])) <= \
            min(max(comp["per_seed_touch"]), max(comp["per_seed_notouch"]))
        assert bool(comp["seed_ranges_overlap"]) == overlap, f"{policy} sigma {sigma}"


def test_design_effect_and_clustered_interval(summary):
    """Outcomes are identical across the 3 training seeds of each evaluation seed (intra-cluster
    correlation 1), so the design effect is the cluster size, 3 (ANOVA estimator; the ratio of the
    sample variance of the cluster means to the binomial variance gives 3 x 5/4 = 3.75 for 5 clusters).
    Either way the effective sample size is the number of clusters, 5 (15 / 3, or 15 / 3.75 = 4 raised
    to the 5-cluster floor that eval/extra_stats.py documents), and the clustered interval is the
    Wilson interval at n_effective = 5."""
    for (policy, sigma), arms in OUTCOMES.items():
        for obs, outcome in zip(("touch", "notouch"), arms):
            cond = _condition(summary, policy, obs, sigma)
            p = sum(outcome) / 5
            if p in (0.0, 1.0):
                continue
            deff, n_eff = float(cond["design_effect"]), float(cond["n_effective"])
            assert 3.0 - 1e-9 <= deff <= 3.75 + 1e-9, f"{policy} {obs} sigma {sigma}: design effect {deff}"
            assert n_eff == pytest.approx(len(EVAL_SEEDS), rel=1e-9), f"{policy} {obs} sigma {sigma}: n_eff {n_eff}"
            lo, hi = cond["success_ci95_clustered"]
            ref_lo, ref_hi = wilson_reference(p * n_eff, n_eff)
            assert lo == pytest.approx(ref_lo, abs=1e-9) and hi == pytest.approx(ref_hi, abs=1e-9)
            plain_lo, plain_hi = cond["success_ci95"]
            assert lo <= plain_lo + 1e-12 and hi >= plain_hi - 1e-12, "clustered interval must not be narrower"
