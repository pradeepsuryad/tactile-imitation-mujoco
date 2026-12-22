"""Check that the expert's action-noise stream is independent of a generator seeded with the bare seed.

The environment draws its scene (hole position, estimate error) from ``default_rng(seed)``.
The first samples of the expert's noise stream must not reproduce any of that generator's
normal draws, otherwise the recorded actions would encode the scene's hidden values.
"""
from __future__ import annotations

import numpy as np

from expert.scripted import ScriptedInsertionExpert


def main() -> int:
    worst = 1.0
    for seed in range(200):
        scene = np.random.default_rng(seed)
        scene.uniform(-1.0, 1.0, size=2)
        scene_normals = scene.normal(0.0, 1.0, size=8)
        noise = ScriptedInsertionExpert(seed, action_noise_mm=0.3)._rng.normal(0.0, 1.0, size=32)
        worst = min(worst, float(np.min(np.abs(noise[:, None] - scene_normals[None, :]))))
    print(f"smallest |expert noise - scene normal| over 200 seeds: {worst:.2e}")
    ok = worst > 1e-9
    print("independent streams" if ok else "STREAMS COINCIDE")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
