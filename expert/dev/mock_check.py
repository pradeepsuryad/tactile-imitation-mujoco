"""Logic check of the expert on the kinematic stand-in (no physics, prints only)."""
from __future__ import annotations

import dataclasses
import sys

from expert.dev.mock_env import MockInsertionEnv
from expert.rollout import TUNING_SEED_BASE, run_episode, summarise
from expert.scripted import ExpertParams, ScriptedInsertionExpert


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    for sigma in (2.0, 4.0):
        for bias in (False, True):
            for noise in (0.0, 0.3):
                params = dataclasses.replace(ExpertParams(), touch_bias_enabled=bias)
                rows = []
                for i in range(n):
                    seed = TUNING_SEED_BASE + i
                    sim = MockInsertionEnv(seed=seed, noise_sigma_mm=sigma)
                    ep = run_episode(sim, ScriptedInsertionExpert(seed, noise, params), seed)
                    rows.append({"seed": seed, "success": ep["success"], "steps": ep["steps"], **ep["diag"]})
                s = summarise(rows)
                print(f"sigma={sigma} bias={bias} noise={noise}: {s['successes']}/{s['n']} "
                      f"steps_ok={s['mean_steps_success']} fail={s['failure_breakdown']} "
                      f"peakF={s['max_peak_obs_force_n']:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
