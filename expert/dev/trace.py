"""Per-step trace of one expert episode in the real environment (debugging and calibration aid).

    python -m expert.dev.trace --seed 20000 --sigma_mm 2 [--set name=value ...]
    python -m expert.dev.trace --seed 20000 --sigma_mm 0 --shift_mm 3 0     # calibration mode

Calibration mode runs with ``noise_sigma_mm = 0`` (the observed hole estimate is then exact)
and hands the expert an estimate displaced by a known amount, so the peg lands at a known
offset from the opening and the centre-of-pressure estimate can be compared with it.
Only observations are used; nothing is written to disk.
"""
from __future__ import annotations

import argparse

import numpy as np

from expert.generate import params_with_overrides
from expert.scripted import ScriptedInsertionExpert, centre_of_pressure_xy
from sim.env import TactileInsertionEnv


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20000)
    ap.add_argument("--sigma_mm", type=float, default=2.0)
    ap.add_argument("--shift_mm", type=float, nargs=2, default=None)
    ap.add_argument("--noise_mm", type=float, default=0.0)
    ap.add_argument("--max_steps", type=int, default=300)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--from_step", type=int, default=0)
    ap.add_argument("--set", dest="overrides", action="append")
    args = ap.parse_args()

    params = params_with_overrides(args.overrides)
    sim = TactileInsertionEnv(seed=args.seed, noise_sigma_mm=args.sigma_mm)
    expert = ScriptedInsertionExpert(args.seed, args.noise_mm, params)
    obs = sim.reset(seed=args.seed)
    shift = None if args.shift_mm is None else np.asarray(args.shift_mm) * 1e-3
    cosines: list[float] = []
    mags: list[float] = []
    for t in range(args.max_steps):
        seen = dict(obs)
        if shift is not None:
            seen["hole_estimate"] = (obs["hole_estimate"] + shift).astype(np.float32)
        a = expert.act(seen)
        ft = obs["wrist_ft"]
        cop = centre_of_pressure_xy(ft, params)
        rel = (obs["state"][:2] - obs["hole_estimate"]) * 1e3
        tax = obs["touch_taxels"]
        if cop is not None and expert.phase.name == "SEARCH" and np.linalg.norm(rel) > 0.7:
            cosines.append(float(cop @ rel / (np.linalg.norm(cop) * np.linalg.norm(rel) + 1e-12)))
            mags.append(float(np.linalg.norm(cop) * 1e3))
        if args.every > 0 and t % args.every == 0 and t >= args.from_step:
            print(f"{t:3d} {expert.phase.name:8s} ee-est_mm=({rel[0]:+6.2f},{rel[1]:+6.2f}) z={obs['state'][2]:.4f} "
                  f"F=({ft[0]:+6.2f},{ft[1]:+6.2f},{ft[2]:+6.2f}) T=({ft[3]:+6.3f},{ft[4]:+6.3f},{ft[5]:+6.3f}) "
                  f"cop_mm={'   none    ' if cop is None else f'({cop[0]*1e3:+5.1f},{cop[1]*1e3:+5.1f})'} "
                  f"taxL={tax[:9].sum():+5.1f} taxR={tax[9:].sum():+5.1f} tmax={np.abs(tax).max():4.1f} "
                  f"a_mm=({a[0]*1e3:+5.2f},{a[1]*1e3:+5.2f},{a[2]*1e3:+5.2f})")
        obs, _r, term, trunc, step_info = sim.step(a)
        if args.every > 0 and t % args.every == 0 and t >= args.from_step:
            print(f"      depth_mm={step_info['insertion_depth_m'] * 1e3:+6.2f} slip_mm={step_info.get('peg_slip_m', 0.0) * 1e3:5.2f}")
        if term or trunc:
            print(f"end at step {t + 1}: success={step_info['success']}")
            break
    if cosines and args.sigma_mm == 0.0:
        c = np.asarray(cosines)
        m = np.asarray(mags)
        print(f"calibration: shift={args.shift_mm} n={c.size} mean cos(cop, offset)={c.mean():+.2f} "
              f"frac cos>0.5={np.mean(c > 0.5):.2f} |cop| mm quartiles={np.round(np.percentile(m, [25, 50, 75]), 1)} "
              f"mean cos where |cop|>3mm={c[m > 3].mean() if np.any(m > 3) else float('nan'):+.2f} (n={int(np.sum(m > 3))})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
