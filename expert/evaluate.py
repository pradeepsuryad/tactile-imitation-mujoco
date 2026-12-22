"""Measure the scripted expert's success rate on tuning seeds (not the evaluation seeds).

    python -m expert.evaluate --sigma_mm 2 --n_episodes 50 --workers 2 --out runs/_scratch/expert/tune_sigma2.json

Action noise is off by default, as in evaluation. Nothing is written to ``data/raw/``.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from expert.generate import params_with_overrides
from expert.rollout import TUNING_SEED_BASE, overlaps_eval_seeds, run_many, summarise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n_episodes", type=int, default=50)
    ap.add_argument("--sigma_mm", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed_base", type=int, default=TUNING_SEED_BASE)
    ap.add_argument("--action_noise_mm", type=float, default=0.0)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--set", dest="overrides", action="append", metavar="NAME=VALUE")
    args = ap.parse_args(argv)

    if overlaps_eval_seeds(args.seed_base, args.n_episodes):
        raise SystemExit("the expert is never tuned on the evaluation seeds; choose another --seed_base")

    params = params_with_overrides(args.overrides)
    seeds = [args.seed_base + i for i in range(args.n_episodes)]
    t0 = time.time()
    rows = run_many(seeds, args.sigma_mm, args.action_noise_mm, params,
                    max(1, min(args.workers, args.n_episodes)), None)
    summary = summarise(rows)
    summary.update({
        "wall_time_s": round(time.time() - t0, 2),
        "sigma_mm": args.sigma_mm,
        "seed_base": args.seed_base,
        "action_noise_mm": args.action_noise_mm,
        "overrides": args.overrides or [],
        "expert_params": params.to_dict(),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "episodes": rows,
    })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    print(f"sigma {args.sigma_mm} mm: {summary['successes']}/{summary['n']} "
          f"({100.0 * summary['success_rate']:.1f}%), mean steps to success "
          f"{summary['mean_steps_success']}, failures {summary['failure_breakdown']} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
