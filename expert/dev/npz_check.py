"""Check generated episode files against the docs/PROTOCOL.md §4 schema."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

EXPECTED = {"state": 4, "hole_estimate": 2, "touch_taxels": 18, "wrist_ft": 6, "action_clean": 3, "action_executed": 3}
SCALARS = {"success", "seed", "sigma_mm", "steps"}


def main() -> int:
    files = sorted(Path(sys.argv[1]).glob("ep_*.npz"))
    bad = 0
    tax_peaks: list[float] = []
    for f in files:
        with np.load(f) as z:
            tax_peak = float(np.abs(z["touch_taxels"]).max())
            force_peak = float(np.linalg.norm(z["wrist_ft"][:, :3], axis=1).max())
            tax_peaks.append(tax_peak)
            if tax_peak > 200.0 or force_peak > 60.0:
                print(f"OUTLIER {f.name} success={bool(z['success'])} steps={int(z['steps'])} "
                      f"max|taxel|={tax_peak:.1f} N max|F|={force_peak:.1f} N")
            keys = set(z.files)
            steps = int(z["steps"])
            ok = keys == set(EXPECTED) | SCALARS
            for k, dim in EXPECTED.items():
                ok = ok and z[k].shape == (steps, dim) and z[k].dtype == np.float32 and bool(np.isfinite(z[k]).all())
            ok = ok and bool(np.all(z["hole_estimate"] == z["hole_estimate"][0]))
            ok = ok and max(float(np.abs(z["action_clean"]).max()),
                            float(np.abs(z["action_executed"]).max())) <= 0.005 + 1e-9
            if not ok:
                bad += 1
                print("BAD", f.name, sorted(keys))
    with np.load(files[0]) as z:
        print("keys:", sorted(z.files), "| first episode steps:", int(z["steps"]), "success:", bool(z["success"]),
              "seed:", int(z["seed"]), "sigma_mm:", float(z["sigma_mm"]))
    print("max|taxel| per episode, percentiles 50/90/100:", np.round(np.percentile(tax_peaks, [50, 90, 100]), 1))
    print(f"{len(files)} files checked, {bad} bad")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
