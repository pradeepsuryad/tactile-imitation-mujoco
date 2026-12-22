"""Re-validate the scripted expert on the current scene (tuning seeds only).

Measures success, steps, force metrics, peg drops and how the DESCEND contact cue
behaves in free space. The environment's ``info`` dict is read here for measurement
only (ground-truth contact, force peaks, peg slip); it is never passed to the expert,
whose decisions use observations alone.

    python -m expert.dev.revalidate --sigma_mm 2 --action_noise_mm 0.3 --workers 2 \
        --out runs/_scratch/<name>/check_sigma2_noise03.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from expert.generate import params_with_overrides
from expert.rollout import TUNING_SEED_BASE, overlaps_eval_seeds
from expert.scripted import ExpertParams, Phase, ScriptedInsertionExpert, pad_imbalance_n
from sim.constants import MAX_STEPS

_W: dict[str, Any] = {}


def _init(sigma_mm: float, noise_mm: float, params: ExpertParams) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from sim.env import TactileInsertionEnv
    _W["env"] = TactileInsertionEnv(seed=0, noise_sigma_mm=sigma_mm)
    _W["noise"] = float(noise_mm)
    _W["params"] = params


def _two_step_level(values: list[float]) -> float:
    """Largest level exceeded on two consecutive steps (what a 2-step debounce sees)."""
    if len(values) < 2:
        return 0.0
    return float(max(min(a, b) for a, b in zip(values[:-1], values[1:])))


def _episode(seed: int) -> dict:
    env, p = _W["env"], _W["params"]
    expert = ScriptedInsertionExpert(seed=seed, action_noise_mm=_W["noise"], params=p)
    obs = env.reset(seed=seed)
    expert.reset()
    contact = False                 # simulator ground truth for the observation being acted on
    first_contact_obs = None
    cue_step = cue_kind = None
    cue_false = False
    d_descend: list[float] = []     # |imbalance - baseline| on pre-contact DESCEND steps
    d_approach: list[float] = []    # |imbalance - running baseline| on APPROACH steps
    fz_pre: list[float] = []
    taxel_pre = 0.0
    peg_dropped, max_slip = False, 0.0
    info: dict = {}
    phases: list[int] = []
    for t in range(MAX_STEPS):
        before, base_before = expert.phase, expert._tax_base
        action = expert.act(obs)
        after = expert.phase
        tax = np.asarray(obs["touch_taxels"], dtype=np.float64)
        fz = float(obs["wrist_ft"][2])
        imb = pad_imbalance_n(tax)
        if not contact:
            taxel_pre = max(taxel_pre, float(np.max(np.abs(tax))))
            fz_pre.append(abs(fz))
            if before == Phase.APPROACH and base_before is not None:
                d_approach.append(abs(imb - base_before))
            elif before == Phase.DESCEND:
                d_descend.append(abs(imb - (expert._tax_base or 0.0)))
        if before == Phase.DESCEND and after != Phase.DESCEND and cue_step is None:
            cue_step = t
            by_taxel = expert._taxel_hits >= p.contact_taxel_steps
            by_fz = abs(fz) > p.contact_fz_n
            cue_kind = ("taxel+fz" if by_taxel and by_fz else "taxel" if by_taxel
                        else "fz" if by_fz else "pass_depth")
            cue_false = cue_kind != "pass_depth" and not contact
        obs, _r, terminated, truncated, info = env.step(action)
        phases.append(int(after))
        if info["contact_made"] and not contact:
            contact, first_contact_obs = True, t + 1
        peg_dropped = peg_dropped or bool(info.get("peg_dropped", False))
        max_slip = max(max_slip, float(info.get("peg_slip_m", 0.0)))
        if terminated or truncated:
            break
    ph = np.asarray(phases)
    return {
        "seed": seed, "success": bool(info["success"]), "steps": len(phases),
        "final_phase": Phase(int(ph[-1])).name,
        "phase_steps": {x.name: int(np.sum(ph == int(x))) for x in Phase},
        "peak_wrist_force_n": float(info["peak_wrist_force_n"]),
        "peak_wrist_force_raw_n": float(info.get("peak_wrist_force_raw_n", np.nan)),
        "force_violation": bool(info["force_violation"]),
        "peg_dropped": peg_dropped, "max_slip_mm": max_slip * 1e3,
        "peg_lost_stop": bool(expert.peg_lost),
        "first_contact_obs": first_contact_obs, "cue_step": cue_step, "cue_kind": cue_kind,
        "cue_false_in_free_space": cue_false,
        "cue_latency_steps": (cue_step - first_contact_obs)
        if (cue_step is not None and first_contact_obs is not None) else None,
        "free_space_max_delta_descend_n": max(d_descend) if d_descend else 0.0,
        "free_space_2step_delta_descend_n": _two_step_level(d_descend),
        "free_space_max_delta_approach_n": max(d_approach) if d_approach else 0.0,
        "free_space_2step_delta_approach_n": _two_step_level(d_approach),
        "free_space_max_abs_fz_n": max(fz_pre) if fz_pre else 0.0,
        "free_space_max_abs_taxel_n": taxel_pre,
        "bias_steps": int(expert.bias_steps), "probe_steps": int(expert.probe_steps),
    }


def _stats(vals: list[float]) -> dict:
    if not vals:
        return {}
    a = np.asarray(vals, dtype=np.float64)
    return {"max": float(a.max()), "p95": float(np.percentile(a, 95)),
            "median": float(np.median(a)), "mean": float(a.mean())}


def summarise(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["success"]]
    bad = [r for r in rows if not r["success"]]
    kinds: dict[str, int] = {}
    for r in rows:
        kinds[str(r["cue_kind"])] = kinds.get(str(r["cue_kind"]), 0) + 1
    breakdown: dict[str, int] = {}
    for r in bad:
        k = f"ended_in_{r['final_phase']}"
        breakdown[k] = breakdown.get(k, 0) + 1
    lat = [r["cue_latency_steps"] for r in rows if r["cue_latency_steps"] is not None]
    return {
        "n": len(rows), "successes": len(ok), "success_rate": len(ok) / len(rows),
        "mean_steps_success": float(np.mean([r["steps"] for r in ok])) if ok else None,
        "median_steps_success": float(np.median([r["steps"] for r in ok])) if ok else None,
        "peak_wrist_force_n": _stats([r["peak_wrist_force_n"] for r in rows]),
        "peak_wrist_force_raw_n": _stats([r["peak_wrist_force_raw_n"] for r in rows]),
        "n_force_violation": sum(r["force_violation"] for r in rows),
        "n_peg_dropped": sum(r["peg_dropped"] for r in rows),
        "n_peg_lost_stop": sum(r["peg_lost_stop"] for r in rows),
        "failure_breakdown": breakdown, "failed_seeds": [r["seed"] for r in bad],
        "cue_kinds": kinds,
        "n_cue_false_in_free_space": sum(r["cue_false_in_free_space"] for r in rows),
        "cue_false_seeds": [r["seed"] for r in rows if r["cue_false_in_free_space"]],
        "cue_latency_steps": _stats(lat),
        "free_space_max_delta_descend_n": _stats([r["free_space_max_delta_descend_n"] for r in rows]),
        "free_space_2step_delta_descend_n": _stats([r["free_space_2step_delta_descend_n"] for r in rows]),
        "free_space_max_delta_approach_n": _stats([r["free_space_max_delta_approach_n"] for r in rows]),
        "free_space_2step_delta_approach_n": _stats([r["free_space_2step_delta_approach_n"] for r in rows]),
        "free_space_max_abs_fz_n": _stats([r["free_space_max_abs_fz_n"] for r in rows]),
        "free_space_max_abs_taxel_n": _stats([r["free_space_max_abs_taxel_n"] for r in rows]),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n_episodes", type=int, default=50)
    ap.add_argument("--sigma_mm", type=float, default=2.0)
    ap.add_argument("--action_noise_mm", type=float, default=0.0)
    ap.add_argument("--seed_base", type=int, default=TUNING_SEED_BASE)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--set", dest="overrides", action="append", metavar="NAME=VALUE")
    args = ap.parse_args(argv)
    if overlaps_eval_seeds(args.seed_base, args.n_episodes):
        raise SystemExit("never measured on the evaluation seeds; choose another --seed_base")
    params = params_with_overrides(args.overrides)
    seeds = [args.seed_base + i for i in range(args.n_episodes)]
    t0 = time.time()
    init = (args.sigma_mm, args.action_noise_mm, params)
    if args.workers <= 1:
        _init(*init)
        rows = [_episode(s) for s in seeds]
    else:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=init) as pool:
            rows = sorted(pool.imap_unordered(_episode, seeds, chunksize=1), key=lambda r: r["seed"])
    summary = summarise(rows)
    summary.update({"wall_time_s": round(time.time() - t0, 2), "workers": args.workers,
                    "sigma_mm": args.sigma_mm, "action_noise_mm": args.action_noise_mm,
                    "seed_base": args.seed_base, "overrides": args.overrides or [],
                    "expert_params": params.to_dict(),
                    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "episodes": rows})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    s = summary
    print(f"sigma {args.sigma_mm} noise {args.action_noise_mm}: {s['successes']}/{s['n']}, "
          f"steps(success) mean {s['mean_steps_success']}, peak F max {s['peak_wrist_force_n'].get('max')}, "
          f"viol {s['n_force_violation']}, dropped {s['n_peg_dropped']}, cue {s['cue_kinds']}, "
          f"false cue {s['n_cue_false_in_free_space']}, fail {s['failure_breakdown']}, "
          f"wall {s['wall_time_s']} s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
