"""Write SYNTHETIC development data (docs/PROTOCOL.md §10.8).

    python -m data.make_synth                 # raw episodes + data/lerobot/_synth_{touch,notouch}
    python -m data.make_synth --raw_only      # only the synthetic raw episodes

The values are random numbers shaped like an insertion episode. They come from no simulation
and no expert, and exist only so that training and loading code can be developed before real
demonstrations exist. Every synthetic raw file carries ``synthetic=True``; the dataset builder
refuses to write such episodes to a real dataset root.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

from data import build_datasets, schema

DEFAULT_SYNTH_RAW_DIR = "runs/_scratch/synth_raw"
HOLE_NOMINAL_XY = np.array([0.50, 0.00])  # docs/PROTOCOL.md §1
HOLE_XY_RANGE_M = 0.010
ACTION_LIMIT_M = 0.005


CENTRE_TAXELS = [1, 4, 7, 10, 13, 16]  # centre column of each 3x3 pad (row-major, left then right)
WEAK_TAXEL = 7                          # kept at 3% amplitude in the "silent" layout
WEAK_TAXEL_GAIN = 0.03


def synth_episode(rng: np.random.Generator, seed: int, success: bool, sigma_mm: float = 2.0,
                  silent_taxels: bool = False) -> dict[str, np.ndarray]:
    """One synthetic raw episode in the docs/PROTOCOL.md §4 layout (plus audit-only extras).

    ``silent_taxels`` mimics a round peg held between flat pads: only the centre column of each
    pad carries load, the other 12 taxels read exactly 0, and one centre taxel is weak (3% of the
    others). With it, the statistics rule of docs/PROTOCOL.md §10.10 must mask 13 taxels and keep 5.
    """
    n = int(rng.integers(120, 181))
    true_xy = HOLE_NOMINAL_XY + rng.uniform(-HOLE_XY_RANGE_M, HOLE_XY_RANGE_M, size=2)
    est_xy = true_xy + rng.normal(0.0, sigma_mm * 1e-3, size=2)

    contact = int(rng.integers(40, 70))  # frame of first contact
    start = np.array([est_xy[0] + rng.normal(0, 0.02), est_xy[1] + rng.normal(0, 0.02), 0.30 + rng.normal(0, 0.01)])
    touch_z = 0.12 + rng.normal(0, 0.002)
    pos = np.zeros((n, 3))
    for t in range(n):
        if t < contact:  # approach and descend
            a = t / contact
            pos[t] = start + a * (np.array([est_xy[0], est_xy[1], touch_z]) - start)
        else:  # spiral search, then sink into the hole when "successful"
            k = t - contact
            radius = min(0.004, 0.00008 * k)
            pos[t, 0] = est_xy[0] + radius * np.cos(0.35 * k)
            pos[t, 1] = est_xy[1] + radius * np.sin(0.35 * k)
            sink = min(0.02, 0.0006 * max(0, k - 30)) if success else 0.0
            pos[t, 2] = touch_z - sink
    pos += rng.normal(0, 0.0002, size=pos.shape)
    # The gripper stays closed, so its width is nearly constant (spread below the 1e-6 m threshold
    # of docs/PROTOCOL.md §10.10): the synthetic datasets then mask it exactly as the real ones do.
    state = np.concatenate([pos, 0.020 + rng.normal(0, 1e-7, size=(n, 1))], axis=1)

    intended = np.zeros((n, 3))
    intended[:-1] = np.diff(pos, axis=0)
    # docs/PROTOCOL.md §10.25: the intended (clean) action and the executed one with collection noise.
    action_clean = np.clip(intended, -ACTION_LIMIT_M, ACTION_LIMIT_M)
    action = np.clip(intended + rng.normal(0, 0.0003, size=intended.shape), -ACTION_LIMIT_M, ACTION_LIMIT_M)

    in_contact = (np.arange(n) >= contact)[:, None]
    taxels = in_contact * np.abs(rng.normal(1.0, 0.5, size=(n, 18))) + np.abs(rng.normal(0, 0.01, size=(n, 18)))
    if silent_taxels:
        gain = np.zeros(18)
        gain[CENTRE_TAXELS] = 1.0
        gain[WEAK_TAXEL] = WEAK_TAXEL_GAIN
        taxels = taxels * gain
    wrist = rng.normal(0, 0.05, size=(n, 6))
    wrist[:, 2] -= in_contact[:, 0] * np.abs(rng.normal(5.0, 1.5, size=n))
    wrist[:, 3:] *= 0.1

    return {
        "state": state.astype(np.float32),
        "hole_estimate": np.repeat(est_xy[None], n, axis=0).astype(np.float32),
        "touch_taxels": taxels.astype(np.float32),
        "wrist_ft": wrist.astype(np.float32),
        "action_clean": action_clean.astype(np.float32),
        "action_executed": action.astype(np.float32),
        "success": np.bool_(success),
        "seed": np.int64(seed),
        "sigma_mm": np.float64(sigma_mm),
        "steps": np.int64(n),
        "synthetic": np.bool_(True),
        "true_hole_xy": true_xy.astype(np.float64),  # audit only; the builder never stores it
    }


def write_synthetic_raw(raw_dir: str | Path, n_episodes: int = 23, n_failed: int = 3, seed: int = 0,
                        silent_taxels: bool = False) -> list[Path]:
    """Write ``n_episodes`` synthetic raw files, ``n_failed`` of them marked unsuccessful."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for old in raw_dir.glob("synth_ep_*.npz"):
        old.unlink()
    rng = np.random.default_rng(seed)
    failed = set(int(i) for i in rng.choice(n_episodes, size=min(n_failed, n_episodes), replace=False))
    paths = []
    for i in range(n_episodes):
        path = raw_dir / f"synth_ep_{i:05d}.npz"
        np.savez(path, **synth_episode(rng, seed=900_000 + i, success=i not in failed, silent_taxels=silent_taxels))
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw_dir", default=DEFAULT_SYNTH_RAW_DIR, help="where the synthetic raw episodes go")
    parser.add_argument("--n_episodes", type=int, default=23)
    parser.add_argument("--n_failed", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--format", dest="fmt", choices=sorted(build_datasets.BACKENDS), default="lerobot")
    parser.add_argument("--out_root", default=None, help="default data/lerobot (data/npz with --format npz)")
    parser.add_argument("--raw_only", action="store_true")
    parser.add_argument("--silent_taxels", action="store_true",
                        help="only the centre taxel column carries load (12 taxels exactly 0, one weak)")
    parser.add_argument("--name_prefix", default="_synth_", help="dataset name prefix; must start with '_'")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    if not args.name_prefix.startswith("_"):
        parser.error("--name_prefix must start with '_' (synthetic data never uses a real dataset name)")

    paths = write_synthetic_raw(args.raw_dir, args.n_episodes, args.n_failed, args.seed, args.silent_taxels)
    logging.info("wrote %d synthetic raw episodes to %s", len(paths), args.raw_dir)
    if args.raw_only:
        return 0
    out_root = Path(args.out_root or build_datasets.DEFAULT_OUT_ROOT[args.fmt])
    manifest = build_datasets.build(
        raw_dir=args.raw_dir, out_root=out_root, name_prefix=args.name_prefix,
        manifest_path=out_root / f"{args.name_prefix}manifest.json", fmt=args.fmt, overwrite=True,
    )
    assert manifest["synthetic"] is True
    assert set(manifest["feature_shapes"]) == set(schema.OBS_MODES)
    return 0 if manifest["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
