"""Generate scripted-expert demonstrations (docs/PROTOCOL.md §4).

    python -m expert.generate --n_episodes N --sigma_mm 2 --workers K --out data/raw/

Writes ``ep_{i:05d}.npz`` (one per episode, kept even when the expert fails) and
``summary.json`` into ``--out``. Episode ``i`` uses seed ``seed_base + i``.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

from expert.rollout import (EVAL_SEED_BASE, EVAL_SEED_COUNT, overlaps_eval_seeds, physical_cores,
                            run_many, summarise)
from expert.scripted import ExpertParams

DEFAULT_ACTION_NOISE_MM = 0.3   # docs/PROTOCOL.md §10.5


def params_with_overrides(overrides: list[str] | None) -> ExpertParams:
    """Apply ``name=value`` overrides (used for tuning runs) to the default parameters."""
    params = ExpertParams()
    if not overrides:
        return params
    fields = {f.name: f for f in dataclasses.fields(ExpertParams)}
    changes = {}
    for item in overrides:
        name, _, raw = item.partition("=")
        if name not in fields:
            raise SystemExit(f"unknown expert parameter: {name}")
        current = getattr(params, name)
        if isinstance(current, bool):
            changes[name] = raw.lower() in ("1", "true", "yes")
        elif isinstance(current, int):
            changes[name] = int(raw)
        elif isinstance(current, float):
            changes[name] = float(raw)
        elif isinstance(current, tuple):
            changes[name] = tuple(type(current[0])(float(v)) for v in raw.split(","))
        else:
            raise SystemExit(f"cannot override parameter {name}")
    return dataclasses.replace(params, **changes)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n_episodes", type=int, required=True)
    ap.add_argument("--sigma_mm", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=max(1, physical_cores() - 2))
    ap.add_argument("--out", type=str, default="data/raw/")
    ap.add_argument("--seed_base", type=int, default=0)
    ap.add_argument("--action_noise_mm", type=float, default=DEFAULT_ACTION_NOISE_MM)
    ap.add_argument("--set", dest="overrides", action="append", metavar="NAME=VALUE",
                    help="override an expert parameter (tuning only)")
    args = ap.parse_args(argv)

    if overlaps_eval_seeds(args.seed_base, args.n_episodes):
        raise SystemExit(
            f"seeds {args.seed_base}..{args.seed_base + args.n_episodes - 1} overlap the evaluation "
            f"seeds {EVAL_SEED_BASE}..{EVAL_SEED_BASE + EVAL_SEED_COUNT - 1}; choose another --seed_base")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stale = sorted(out.glob("ep_[0-9][0-9][0-9][0-9][0-9].npz"))
    for f in stale:
        f.unlink()
    if stale:
        print(f"removed {len(stale)} episode files from an earlier run in {out}")

    params = params_with_overrides(args.overrides)
    seeds = [args.seed_base + i for i in range(args.n_episodes)]
    workers = max(1, min(args.workers, args.n_episodes))
    t0 = time.time()
    rows = run_many(seeds, args.sigma_mm, args.action_noise_mm, params, workers, str(out))
    wall = time.time() - t0

    summary = summarise(rows)
    summary.update({
        "wall_time_s": round(wall, 2),
        "workers": workers,
        "sigma_mm": args.sigma_mm,
        "seed_base": args.seed_base,
        "action_noise_mm": args.action_noise_mm,
        "action_arrays": {
            "action_clean": "the expert's intended action, clipped and cast to float32; the training label "
                            "(docs/PROTOCOL.md §10.25)",
            "action_executed": "action sent to env.step: action_clean plus the data-collection noise, clipped "
                               "and cast to float32; replaying it reproduces the episode",
        },
        "expert_params": params.to_dict(),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "episodes": rows,
    })
    with open(out / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    print(f"{summary['successes']}/{summary['n']} successful "
          f"({100.0 * summary['success_rate']:.1f}%), mean steps {summary['mean_steps']:.1f}, "
          f"wall {wall:.1f} s with {workers} workers -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
