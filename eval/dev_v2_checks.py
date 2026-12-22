"""Development checks of the evaluation code: tamper detection, fingerprint refusal, unbalanced arms, cut flags, worker count and failure-mode precedence (scratch outputs only, never results/).

    python -m eval.dev_v2_checks
"""
from __future__ import annotations

import filecmp
import json
import os
import runpy
import shutil
import sys
from pathlib import Path

from eval import extra_stats, recompute_check, run_all
from eval.metrics import TIME_LIMIT_S, classify_failure

S = Path("runs/_scratch/eval_dev_v2")
# Tested prototype of eval.extra_stats (development scratch, not part of the repository).
PROTO_DIR = Path(os.environ.get("EXTRA_STATS_PROTO_DIR", "runs/_scratch/extra_stats_prototype"))
out: dict = {}


def fresh(name: str) -> Path:
    d = S / name
    shutil.rmtree(d, ignore_errors=True)
    return d


def _main() -> None:
    # 1. prototype tests against the ported module
    if (PROTO_DIR / "test_proto.py").is_file():
        sys.modules["proto_extra_stats"] = extra_stats
        sys.path.insert(0, str(PROTO_DIR))
        runpy.run_path(str(PROTO_DIR / "test_proto.py"), run_name="__main__")
        out["proto_tests_on_port"] = "passed"
    else:
        out["proto_tests_on_port"] = f"skipped ({PROTO_DIR} not present)"

    # 5. worker count: 1 vs 2 workers, byte for byte
    base = ["--dummy", "--mock_env", "--n_episodes", "6", "--chunk", "2"]
    a, b = fresh("w1"), fresh("w2")
    assert run_all.main(base + ["--workers", "1", "--out_dir", str(a)]) == 0
    assert run_all.main(base + ["--workers", "2", "--out_dir", str(b)]) == 0
    files = sorted(p.name for p in (a / "eval").glob("*.jsonl"))
    same = [filecmp.cmp(a / "eval" / f, b / "eval" / f, shallow=False) for f in files]
    out["workers_1_vs_2"] = {"files": len(files), "identical": sum(same)}
    assert all(same)
    chk = recompute_check.check(a, runs_dir=Path("runs"))
    out["recompute_w1"] = {"errors": chk.errors[:3], "n_checked": chk.n_checked}
    assert not chk.errors

    # 1b. tamper one jsonl value in a scratch copy -> must fail
    t = fresh("tamper")
    shutil.copytree(a, t)
    f = t / "eval" / "act_touch_s0_sigma2.jsonl"
    lines = f.read_text().splitlines()
    r = json.loads(lines[0])
    r["success"] = not r["success"]
    r["failure_mode"] = "none" if r["success"] else "timeout_searching"
    lines[0] = json.dumps(r)
    f.write_text("\n".join(lines) + "\n")
    chk = recompute_check.check(t, runs_dir=Path("runs"))
    out["tamper_success_flip"] = {"n_errors": len(chk.errors), "extra_field_errors": [e for e in chk.errors if any(
        k in e for k in ("clustered", "design_effect", "n_effective", "capped", "signflip", "per_seed_touch", "overlap"))][:6]}
    assert chk.errors

    # 2. fingerprint refusal: a record whose fingerprint is not the current one
    fp = fresh("fingerprint")
    shutil.copytree(a, fp)
    f = fp / "eval" / "act_notouch_s1_sigma4.jsonl"
    recs = [json.loads(x) for x in f.read_text().splitlines()]
    for rr in recs:
        rr["policy_fingerprint"] = "0000000000000000"
    f.write_text("".join(json.dumps(rr) + "\n" for rr in recs))
    chk = recompute_check.check(fp, runs_dir=Path("runs"))
    out["fingerprint_refusal"] = [e for e in chk.errors if "REFUSED" in e]
    assert out["fingerprint_refusal"]

    # 3. EVAL-2: an unbalanced arm is listed, not compared
    u = fresh("unbalanced")
    shutil.copytree(a, u)
    (u / "eval" / "diffusion_notouch_s2_sigma2.jsonl").unlink()
    from eval.metrics import load_eval_dir, summarize  # noqa: E402

    summ = summarize(load_eval_dir(u / "eval"))
    (u / "summary.json").write_text(json.dumps(summ))
    chk = recompute_check.check(u, runs_dir=Path("runs"))
    out["unbalanced"] = {"skipped": summ["skipped_comparisons"], "n_comparisons": len(summ["comparisons"]),
                         "recompute_errors": chk.errors[:3]}
    assert len(summ["comparisons"]) == 3 and not chk.errors

    # 4. cut flags: first-N eval seeds per sigma, N per run, training-seed subset, all by flags
    c = fresh("cut")
    assert run_all.main(["--dummy", "--mock_env", "--workers", "2", "--n_episodes", "6", "--n_episodes_sigma", "4=3",
                         "--runs", "*_s[01]", "--out_dir", str(c)]) == 0
    summ = json.loads((c / "summary.json").read_text())
    chk = recompute_check.check(c, runs_dir=Path("runs"))
    out["cut"] = {"n_by_condition": sorted({(x["sigma_mm"], x["n_episodes"], len(x["per_seed_success"])) for x in summ["conditions"]}),
                  "eval_seeds_by_sigma": summ["eval_seeds_by_sigma"], "comparisons": len(summ["comparisons"]),
                  "recompute_errors": chk.errors[:3]}
    assert not chk.errors

    # 6. failure-mode precedence on known cases (dropped peg uses the frozen depth; contact from substeps)
    cases = {
        "dropped_before_any_contact": (classify_failure(False, False, 0.0, 0.0, 0.01, False), "no_contact"),
        "dropped_after_contact_depth0": (classify_failure(False, True, 0.2, 0.0, 0.01, False), "timeout_searching"),
        "dropped_partly_inserted": (classify_failure(False, True, 0.7, 0.005, 0.01, False), "jammed"),
        "dropped_pressing_surface": (classify_failure(False, True, 0.8, 0.0, 0.01, False), "stuck_on_surface"),
        "drifted_away_no_contact": (classify_failure(False, False, 0.0, 0.0, 0.2, False), "diverged"),
        "success_wins": (classify_failure(True, False, 0.0, 0.02, 0.5, True), "none"),
    }
    out["failure_cases"] = {k: v[0] == v[1] for k, v in cases.items()}
    assert all(out["failure_cases"].values())
    out["time_limit_s"] = TIME_LIMIT_S
    (S / "v2_checks.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=1, default=str))
    print("dev_v2_checks: ALL OK")


if __name__ == "__main__":
    _main()
