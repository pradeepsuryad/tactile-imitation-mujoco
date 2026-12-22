"""Print the per-episode rows of one or more expert evaluation JSON files."""
from __future__ import annotations

import json
import sys


def main() -> int:
    only_failed = "--failed" in sys.argv
    for path in [a for a in sys.argv[1:] if not a.startswith("--")]:
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        print(f"{path}: {d['successes']}/{d['n']} mean_steps_success={d['mean_steps_success']} "
              f"median={d['median_steps_success']} fail={d['failure_breakdown']} "
              f"meanpeakF={d['mean_peak_obs_force_n']:.1f} maxpeakF={d['max_peak_obs_force_n']:.1f} wall={d['wall_time_s']}")
        for r in d["episodes"]:
            if only_failed and r["success"]:
                continue
            ps = {k: v for k, v in r["phase_steps"].items() if v}
            print(f"  seed={r['seed']} ok={int(r['success'])} steps={r['steps']} end={r['final_phase']} {ps} "
                  f"peakF={r['peak_obs_force_n']:.1f} bias={r['bias_steps']} probe={r['probe_steps']} "
                  f"z_end={r['final_ee_z_m']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
