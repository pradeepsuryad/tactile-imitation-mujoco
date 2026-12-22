#!/usr/bin/env bash
# Development check: dummy policy on the REAL env, 12 grid names x sigma {2,4} x 4 episodes, 2 workers,
# then recompute_check, then harness_check. Scratch only (never results/).
set -euo pipefail
S=${SCRATCH:-runs/_scratch/eval_dev_v2}
SMOKE=${SMOKE_RUNS:-runs/_scratch/eval_dev/smoke_runs}   # written by eval/dev_smoke_runs.sh
rm -rf "$S/dryrun"
python -m eval.run_all --dummy --n_episodes 4 --workers 2 --out_dir "$S/dryrun" > "$S/dryrun.log" 2>&1
tail -n 3 "$S/dryrun.log"
python -m eval.recompute_check --out_dir "$S/dryrun"
python -m eval.harness_check --out "$S/harness_check.json" --n_seeds 4 --diffusion_inference_steps 8 \
  --policy_runs "$SMOKE/act_touch_s0:touch" \
  "$SMOKE/diffusion_touch_s0:touch" > "$S/harness_check.log" 2>&1
tail -n 5 "$S/harness_check.log"
echo "dev_v2_dryrun: ALL OK"
