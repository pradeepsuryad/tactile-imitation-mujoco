"""Statistics and failure-mode rule tests (docs/PROTOCOL.md §8).

Reference values are computed here independently (closed forms, scipy, a hand-written
bootstrap) and compared with eval/stats.py and eval/metrics.py.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from tests.helpers import REPO_ROOT, mcnemar_exact_reference, require, require_attr, wilson_reference


@pytest.fixture(scope="module")
def stats():
    return require("eval.stats")


# --------------------------------------------------------------------------- Wilson
@pytest.mark.parametrize(
    "k, n, low, high",
    [
        (45, 50, 0.786, 0.957),   # the worked example in the test plan
        (0, 50, 0.000, 0.071),
        (50, 50, 0.929, 1.000),
        (75, 150, 0.421, 0.579),
        (1, 2, 0.0945, 0.9055),
        (135, 150, 0.8416, 0.9385),
    ],
)
def test_wilson_known_values(stats, k, n, low, high):
    """Reference values are rounded to three or four decimals, hence the 6e-4 tolerance."""
    wilson = require_attr(stats, ["wilson_ci"])
    lo, hi = wilson(k, n)
    assert lo == pytest.approx(low, abs=6e-4)
    assert hi == pytest.approx(high, abs=6e-4)


def test_wilson_matches_closed_form_and_scipy(stats):
    from scipy.stats import binomtest

    wilson = require_attr(stats, ["wilson_ci"])
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(1, 400))
        k = int(rng.integers(0, n + 1))
        lo, hi = wilson(k, n)
        ref_lo, ref_hi = wilson_reference(k, n)
        assert lo == pytest.approx(ref_lo, abs=1e-9) and hi == pytest.approx(ref_hi, abs=1e-9)
        sp = binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
        assert lo == pytest.approx(sp.low, abs=1e-6) and hi == pytest.approx(sp.high, abs=1e-6)
        assert 0.0 <= lo <= k / n <= hi <= 1.0


def test_wilson_rejects_impossible_counts(stats):
    wilson = require_attr(stats, ["wilson_ci"])
    with pytest.raises(ValueError):
        wilson(51, 50)
    with pytest.raises(ValueError):
        wilson(-1, 50)


# --------------------------------------------------------------------------- paired bootstrap
def _reference_bootstrap(diff: np.ndarray, n_resamples: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples)
    for r in range(n_resamples):
        means[r] = diff[rng.integers(0, diff.size, size=diff.size)].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _example_diff() -> np.ndarray:
    """50 evaluation seeds, 3 training seeds per condition: per-seed touch-minus-notouch."""
    rng = np.random.default_rng(42)
    touch = rng.random((3, 50)) < 0.8
    notouch = rng.random((3, 50)) < 0.6
    return touch.mean(axis=0) - notouch.mean(axis=0)


def test_bootstrap_reproducible_with_seed_0(stats):
    boot = require_attr(stats, ["paired_bootstrap_ci"])
    diff = _example_diff()
    first = boot(diff, n_resamples=10_000, seed=0)
    second = boot(diff, n_resamples=10_000, seed=0)
    assert first == second
    assert boot(diff) == first, "defaults must be 10,000 resamples with seed 0 (docs/PROTOCOL.md §8)"
    assert boot(diff, n_resamples=10_000, seed=1) != first


def test_bootstrap_agrees_with_an_independent_implementation(stats):
    boot = require_attr(stats, ["paired_bootstrap_ci"])
    diff = _example_diff()
    lo, hi = boot(diff, n_resamples=10_000, seed=0)
    ref_lo, ref_hi = _reference_bootstrap(diff, 10_000, seed=123)
    assert lo < float(diff.mean()) < hi
    # Different random streams: agreement to Monte-Carlo accuracy.
    assert lo == pytest.approx(ref_lo, abs=0.015)
    assert hi == pytest.approx(ref_hi, abs=0.015)
    # Normal approximation as a second, analytic reference.
    se = diff.std(ddof=1) / np.sqrt(diff.size)
    assert lo == pytest.approx(diff.mean() - 1.96 * se, abs=0.02)
    assert hi == pytest.approx(diff.mean() + 1.96 * se, abs=0.02)


def test_bootstrap_degenerate_inputs(stats):
    boot = require_attr(stats, ["paired_bootstrap_ci"])
    assert boot(np.zeros(50)) == (0.0, 0.0)
    assert boot(np.ones(50)) == (1.0, 1.0)
    assert boot(-np.ones(50)) == (-1.0, -1.0)


def test_bootstrap_resamples_whole_evaluation_seeds(stats):
    """A difference carried by one evaluation seed must appear in the interval width:
    resampling is over the 50 seeds, not over the 150 pooled episodes."""
    boot = require_attr(stats, ["paired_bootstrap_ci"])
    diff = np.zeros(50)
    diff[0] = 1.0
    lo, hi = boot(diff)
    assert lo == 0.0
    assert hi == pytest.approx(0.06, abs=0.021)  # 97.5th percentile of Binomial(50, 1/50) / 50


# --------------------------------------------------------------------------- McNemar
@pytest.mark.parametrize(
    "b, c, expected",
    [
        (8, 2, 0.109375),          # 2 * (1 + 10 + 45) / 1024
        (2, 8, 0.109375),
        (10, 0, 0.001953125),      # 2 / 1024
        (5, 5, 1.0),
        (0, 0, 1.0),
        (1, 0, 1.0),
        (15, 5, 0.04138946533203125),
    ],
)
def test_mcnemar_hand_built_tables(stats, b, c, expected):
    mcnemar = require_attr(stats, ["mcnemar_exact"])
    assert mcnemar(b, c) == pytest.approx(expected, abs=1e-12)
    assert mcnemar(b, c) == pytest.approx(mcnemar_exact_reference(b, c), abs=1e-12)


def test_mcnemar_matches_scipy_binomial_test(stats):
    from scipy.stats import binomtest

    mcnemar = require_attr(stats, ["mcnemar_exact"])
    for b in range(0, 14):
        for c in range(0, 14):
            if b + c == 0:
                continue
            assert mcnemar(b, c) == pytest.approx(binomtest(b, b + c, 0.5).pvalue, abs=1e-9)


def test_mcnemar_counts_from_paired_outcomes(stats):
    counts = require_attr(stats, ["mcnemar_counts"])
    touch = [True, True, True, False, False, True, False, True]
    notouch = [True, False, False, False, True, False, False, True]
    assert counts(touch, notouch) == (3, 1)
    with pytest.raises(ValueError):
        counts([True], [True, False])


# --------------------------------------------------------------------------- failure modes
def _classify(**overrides) -> str:
    metrics = require("eval.metrics")
    classify = require_attr(metrics, ["classify_failure"])
    episode = dict(
        success=False, contact_made=True, contact_fraction=0.3, insertion_depth_m=0.0,
        max_xy_dist_from_estimate_m=0.01, nonfinite=False,
    )
    episode.update(overrides)
    return classify(**episode)


def test_failure_mode_rules():
    assert _classify(success=True) == "none"
    assert _classify(contact_made=False, contact_fraction=0.0) == "no_contact"
    assert _classify(contact_fraction=0.60, insertion_depth_m=0.0005) == "stuck_on_surface"
    assert _classify(contact_fraction=0.59, insertion_depth_m=0.0005) == "timeout_searching"
    assert _classify(contact_fraction=0.9, insertion_depth_m=0.001) == "jammed"
    assert _classify(contact_fraction=0.9, insertion_depth_m=0.0149) == "jammed"
    assert _classify(max_xy_dist_from_estimate_m=0.081) == "diverged"
    assert _classify(max_xy_dist_from_estimate_m=0.079) == "timeout_searching"
    assert _classify(nonfinite=True) == "diverged"
    assert _classify(max_xy_dist_from_estimate_m=float("nan")) == "diverged"
    assert _classify() == "timeout_searching"


def test_failure_modes_are_the_contract_set_and_success_is_never_a_failure():
    protocol = require("eval.protocol")
    assert set(protocol.FAILURE_MODES) == {
        "none", "no_contact", "stuck_on_surface", "jammed", "timeout_searching", "diverged"
    }
    assert _classify(success=True, contact_made=False, max_xy_dist_from_estimate_m=1.0) == "none"
    rng = np.random.default_rng(0)
    for _ in range(300):
        label = _classify(
            success=bool(rng.random() < 0.3),
            contact_made=bool(rng.random() < 0.7),
            contact_fraction=float(rng.random()),
            insertion_depth_m=float(rng.uniform(-0.002, 0.03)),
            max_xy_dist_from_estimate_m=float(rng.uniform(0, 0.12)),
            nonfinite=bool(rng.random() < 0.05),
        )
        assert label in protocol.FAILURE_MODES


def test_protocol_constants_match_contract():
    protocol = require("eval.protocol")
    assert protocol.eval_seeds() == [10_000 + i for i in range(50)]
    assert tuple(protocol.SIGMAS_MM) == (2.0, 4.0)
    assert protocol.BOOTSTRAP_RESAMPLES == 10_000 and protocol.BOOTSTRAP_SEED == 0
    assert tuple(protocol.TRAIN_SEEDS) == (0, 1, 2)
    assert set(protocol.POLICIES) == {"act", "diffusion"}
    assert set(protocol.OBS_MODES) == {"touch", "notouch"}


# --------------------------------------------------------------------------- results recompute
CONTRACT_RECORD_FIELDS = (
    "run", "policy", "obs", "seed", "sigma_mm", "eval_seed", "success", "steps", "time_s",
    "insertion_depth_m", "peak_wrist_force_n", "force_violation", "contact_made", "failure_mode",
)


def _load_results():
    summary_path = REPO_ROOT / "results" / "summary.json"
    eval_dir = REPO_ROOT / "results" / "eval"
    if not summary_path.exists() or not any(eval_dir.glob("*.jsonl")):
        pytest.skip("results/summary.json and results/eval/*.jsonl do not exist yet (run make eval)")
    records = []
    for path in sorted(eval_dir.glob("*.jsonl")):
        records += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return json.loads(summary_path.read_text()), records


def test_results_records_have_contract_fields_and_paired_seeds():
    _, records = _load_results()
    by_file: dict[tuple, list[int]] = {}
    for rec in records:
        for field in CONTRACT_RECORD_FIELDS:
            assert field in rec, f"record is missing {field!r}"
        assert rec["time_s"] == pytest.approx(rec["steps"] / 20)
        assert bool(rec["success"]) == (rec["failure_mode"] == "none")
        assert "true_hole_xy" not in rec
        by_file.setdefault((rec["run"], rec["sigma_mm"]), []).append(rec["eval_seed"])
    seed_sets = {tuple(sorted(v)) for v in by_file.values()}
    assert len(seed_sets) == 1, "every run and sigma must use the same evaluation seeds"
    seeds = list(seed_sets.pop())
    assert seeds == [10_000 + i for i in range(len(seeds))], "evaluation seeds must be 10000 + i"
    assert len(seeds) == len(set(seeds))


def test_summary_is_recomputable_from_the_episode_records():
    summary, records = _load_results()
    assert summary["protocol"] == "CONTRACTS v1"
    for cond in summary["conditions"]:
        recs = [
            r for r in records
            if r["policy"] == cond["policy"] and r["obs"] == cond["obs"]
            and float(r["sigma_mm"]) == float(cond["sigma_mm"]) and r["run"] != "expert"
        ]
        n = len(recs)
        k = sum(bool(r["success"]) for r in recs)
        assert cond["n_episodes"] == n
        assert cond["success_rate"] == pytest.approx(k / n, abs=1e-9)
        lo, hi = wilson_reference(k, n)
        assert cond["success_ci95"][0] == pytest.approx(lo, abs=1e-6)
        assert cond["success_ci95"][1] == pytest.approx(hi, abs=1e-6)
        per_seed = [
            np.mean([bool(r["success"]) for r in recs if r["seed"] == s])
            for s in sorted({r["seed"] for r in recs})
        ]
        assert cond["per_seed_success"] == pytest.approx(per_seed, abs=1e-9)
        assert cond["mean_peak_force_n"] == pytest.approx(
            float(np.mean([r["peak_wrist_force_n"] for r in recs])), abs=1e-6
        )
        assert cond["force_violation_rate"] == pytest.approx(
            float(np.mean([bool(r["force_violation"]) for r in recs])), abs=1e-9
        )
        times = [r["time_s"] for r in recs if r["success"]]
        if times:
            assert cond["median_time_s_success"] == pytest.approx(float(np.median(times)), abs=1e-9)
        modes: dict[str, int] = {}
        for r in recs:
            if r["failure_mode"] != "none":
                modes[r["failure_mode"]] = modes.get(r["failure_mode"], 0) + 1
        reported = {m: c for m, c in cond["failure_modes"].items() if c and m != "none"}
        assert reported == modes

    for comp in summary["comparisons"]:
        def table(obs: str) -> dict[tuple[int, int], bool]:
            return {
                (r["seed"], r["eval_seed"]): bool(r["success"]) for r in records
                if r["policy"] == comp["policy"] and r["obs"] == obs
                and float(r["sigma_mm"]) == float(comp["sigma_mm"]) and r["run"] != "expert"
            }

        touch, notouch = table("touch"), table("notouch")
        assert set(touch) == set(notouch), "touch and notouch episodes are not paired"
        diff = np.mean(list(touch.values())) - np.mean(list(notouch.values()))
        assert comp["touch_minus_notouch"] == pytest.approx(diff, abs=1e-9)
        b = sum(touch[key] and not notouch[key] for key in touch)
        c = sum(notouch[key] and not touch[key] for key in touch)
        assert comp["mcnemar_p"] == pytest.approx(mcnemar_exact_reference(b, c), abs=1e-9)
        eval_seeds = sorted({key[1] for key in touch})
        per_seed_diff = np.array([
            np.mean([v for key, v in touch.items() if key[1] == s])
            - np.mean([v for key, v in notouch.items() if key[1] == s])
            for s in eval_seeds
        ])
        ref_lo, ref_hi = _reference_bootstrap(per_seed_diff, 10_000, seed=7)
        assert comp["paired_bootstrap_ci95"][0] == pytest.approx(ref_lo, abs=0.02)
        assert comp["paired_bootstrap_ci95"][1] == pytest.approx(ref_hi, abs=0.02)
        assert comp["paired_bootstrap_ci95"][0] <= diff <= comp["paired_bootstrap_ci95"][1]

    for entry in summary["expert"]:
        recs = [r for r in records if r["run"] == "expert" and float(r["sigma_mm"]) == float(entry["sigma_mm"])]
        if recs:
            assert entry["success_rate"] == pytest.approx(np.mean([bool(r["success"]) for r in recs]), abs=1e-9)
