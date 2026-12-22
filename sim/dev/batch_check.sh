#!/bin/bash
# Physics batch check: the two target tests, the expert on tuning seeds, then the full acceptance.
# One process at a time. Run from the repo root.
set -u
OUT=runs/_scratch/sim_dev
mkdir -p "$OUT"
cp sim/acceptance_results.json sim/acceptance_results_pre_physics_batch.json
echo "== pytest $(date +%T)"
nice -n 10 python -m pytest -q -p no:cacheprovider \
  "tests/test_sensors.py::test_target_does_not_wind_up_below_a_surface" \
  "tests/test_env_contract.py::test_action_is_clipped_to_5mm"
echo "pytest rc=$?"
echo "== expert sigma 2 noise 0.3 $(date +%T)"
nice -n 10 python -m expert.evaluate --n_episodes 50 --sigma_mm 2 --workers 1 --seed_base 20000 \
  --action_noise_mm 0.3 --out "$OUT/expert_sigma2_noise03.json"
echo "expert s2 rc=$?"
echo "== expert sigma 4 noise 0 $(date +%T)"
nice -n 10 python -m expert.evaluate --n_episodes 50 --sigma_mm 4 --workers 1 --seed_base 20000 \
  --action_noise_mm 0.0 --out "$OUT/expert_sigma4_noise0.json"
echo "expert s4 rc=$?"
echo "== acceptance $(date +%T)"
nice -n 10 python -m sim.acceptance
echo "acceptance rc=$? $(date +%T)"
