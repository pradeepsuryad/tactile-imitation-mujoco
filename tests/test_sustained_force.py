"""Sustained force metrics (docs/PROTOCOL.md §10.24) on hand-made force traces.

The sustained peak is the episode maximum of the rolling median of the unclipped wrist-force
magnitude over 5 control steps (the available prefix before step 5). A single-step contact spike
must not count as a sustained load; a push that lasts at least 3 of 5 steps must.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from tests.helpers import require

LIMIT = 60.0


def _metrics():
    m = require("eval.metrics")
    if not callable(getattr(m, "sustained_peak_force", None)):
        pytest.skip("eval/metrics.py has no sustained_peak_force()")
    return m


def test_single_step_spike_does_not_count():
    m = _metrics()
    trace = [5.0] * 20 + [400.0] + [5.0] * 20   # a grasp-contact-like spike in one control step
    assert max(trace) > LIMIT                    # the single-step peak is a violation ...
    s = m.sustained_peak_force(trace)
    assert s == pytest.approx(5.0)               # ... the sustained peak is not
    assert not m.is_force_violation_sustained(s)


def test_two_step_spike_does_not_count():
    m = _metrics()
    trace = [10.0] * 10 + [300.0, 300.0] + [10.0] * 10   # 2 of 5 steps: never the median
    assert m.sustained_peak_force(trace) == pytest.approx(10.0)


def test_sustained_push_counts():
    m = _metrics()
    trace = [5.0] * 10 + [80.0] * 6 + [5.0] * 10
    s = m.sustained_peak_force(trace)
    assert s == pytest.approx(80.0)
    assert m.is_force_violation_sustained(s)


def test_three_of_five_steps_is_sustained():
    m = _metrics()
    trace = [0.0] * 10 + [70.0, 70.0, 70.0] + [0.0] * 10
    assert m.sustained_peak_force(trace) == pytest.approx(70.0)


def test_threshold_is_strict_like_force_violation():
    m = _metrics()
    assert not m.is_force_violation_sustained(60.0)
    assert m.is_force_violation_sustained(60.0001)


def test_prefix_before_window_and_empty_episode():
    m = _metrics()
    assert m.rolling_median_prefix([1.0, 3.0, 2.0, 10.0, 4.0, 5.0]) == pytest.approx([1.0, 2.0, 2.0, 2.5, 3.0, 4.0])
    assert m.sustained_peak_force([]) == 0.0


def test_sustained_never_exceeds_single_step_peak():
    m = _metrics()
    rng = np.random.default_rng(0)
    for _ in range(200):
        tr = list(np.abs(rng.standard_cauchy(int(rng.integers(1, 60)))) * 10.0)
        assert m.sustained_peak_force(tr) <= max(tr) + 1e-12


def test_recompute_restatement_agrees():
    m = _metrics()
    rc = require("eval.recompute_check")
    rng = np.random.default_rng(1)
    for _ in range(100):
        tr = [float(v) for v in np.abs(rng.normal(20, 30, int(rng.integers(0, 40))))]
        assert rc.sustained_from_trace(tr) == pytest.approx(m.sustained_peak_force(tr))


def test_step_force_rebuilt_from_running_peak_and_observation():
    ro = require("eval.rollout")
    ft = np.array([0.0, 3.0, 4.0, 0, 0, 0], dtype=np.float32)
    # the running peak rose this step: the step's value is the new peak (exact)
    f, src, lb = ro.step_wrist_force_n({"peak_wrist_force_n": 90.0}, {"wrist_ft": ft}, prev_peak_n=50.0)
    assert (f, src, lb) == (90.0, "peak_and_obs", False)
    # it did not rise: the unclipped observation norm, capped by the peak
    f, _, lb = ro.step_wrist_force_n({"peak_wrist_force_n": 90.0}, {"wrist_ft": ft}, prev_peak_n=90.0)
    assert f == pytest.approx(5.0) and not lb
    # a clipped force component: a lower bound, flagged
    sat = np.array([0.0, 0.0, ro.WRIST_FORCE_RANGE_N, 0, 0, 0], dtype=np.float32)
    f, _, lb = ro.step_wrist_force_n({"peak_wrist_force_n": 900.0}, {"wrist_ft": sat}, prev_peak_n=900.0)
    assert lb and f == pytest.approx(ro.WRIST_FORCE_RANGE_N) and f > LIMIT
    # the environment's own per-step value wins when present
    f, src, _ = ro.step_wrist_force_n({"wrist_force_n": 12.5, "peak_wrist_force_n": 90.0}, {"wrist_ft": ft}, 90.0)
    assert (f, src) == (12.5, "info")


def _record(i: int, sustained: float, peak: float, trace: list[float]) -> dict:
    return {"run": "act_touch_s0", "policy": "act", "obs": "touch", "seed": 0, "sigma_mm": 2, "eval_seed": 10_000 + i,
            "success": False, "steps": 300, "time_s": 15.0, "insertion_depth_m": 0.0, "peak_wrist_force_n": peak,
            "force_violation": peak > LIMIT, "contact_made": True, "failure_mode": "timeout_searching",
            "contact_fraction": 0.1, "max_xy_dist_from_estimate_m": 0.01, "nonfinite": False, "final_xy_error_mm": 5.0,
            "sustained_peak_wrist_force_n": sustained, "force_violation_sustained": sustained > LIMIT,
            "wrist_force_trace_n": trace}


def test_summary_fields_and_recompute(tmp_path):
    m = _metrics()
    rc = require("eval.recompute_check")
    spike = [5.0] * 20 + [400.0] + [5.0] * 20
    push = [5.0] * 10 + [80.0] * 6 + [5.0] * 10
    recs = [_record(0, m.sustained_peak_force(spike), 400.0, spike), _record(1, m.sustained_peak_force(push), 80.0, push)]
    summary = m.summarize(recs, n_resamples=100)
    c = summary["conditions"][0]
    assert c["force_violation_rate"] == 1.0                      # §8 field unchanged: both peaks above 60 N
    assert c["force_violation_sustained_rate"] == 0.5             # only the push is sustained
    assert c["mean_sustained_peak_force_n"] == pytest.approx((5.0 + 80.0) / 2)
    summary["bootstrap"] = {"n_resamples": 10_000, "seed": 0}     # recompute asserts the protocol setting
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "act_touch_s0_sigma2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    chk = rc.check(tmp_path)
    assert chk.errors == []
    # tamper: a stored sustained value that its own trace does not give
    recs[0]["sustained_peak_wrist_force_n"] = 61.0
    recs[0]["force_violation_sustained"] = True
    (tmp_path / "eval" / "act_touch_s0_sigma2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    errs = rc.check(tmp_path).errors
    assert any("trace gives" in e for e in errs) and any("force_violation_sustained_rate" in e for e in errs)


def test_older_records_give_none_not_a_guess():
    m = _metrics()
    rec = _record(0, 5.0, 10.0, [5.0])
    for k in ("sustained_peak_wrist_force_n", "force_violation_sustained", "wrist_force_trace_n"):
        rec.pop(k)
    c = m.summarize([rec], n_resamples=10)["conditions"][0]
    assert c["mean_sustained_peak_force_n"] is None and c["force_violation_sustained_rate"] is None


def test_mock_rollout_records_the_trace():
    ro = require("eval.rollout")
    mock = require("eval.mock_env")
    dummy = require("eval.dummy_policy")
    m = _metrics()
    pol = dummy.DummyPolicy(obs_mode="touch", seed=0)
    rec = ro.run_episode(pol, 10_000, 2.0, env_factory=lambda s, sg: mock.MockInsertionEnv(seed=s, noise_sigma_mm=sg))
    assert len(rec["wrist_force_trace_n"]) == rec["steps"]
    assert rec["sustained_peak_wrist_force_n"] == pytest.approx(m.sustained_peak_force(rec["wrist_force_trace_n"]), abs=1e-3)
    assert rec["sustained_peak_wrist_force_n"] <= rec["peak_wrist_force_n"] + 1e-9
    assert rec["force_violation_sustained"] == (rec["sustained_peak_wrist_force_n"] > LIMIT)
    assert max(rec["wrist_force_trace_n"], default=0.0) == pytest.approx(rec["peak_wrist_force_n"], abs=1e-3)
