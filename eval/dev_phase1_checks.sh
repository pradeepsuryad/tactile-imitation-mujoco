#!/usr/bin/env bash
# Development check: the whole set of harness checks, in order, at most 2 processes.
# Scratch folder: $SCRATCH (default runs/_scratch/eval_dev). Nothing is written to results/.
set -euo pipefail
S=${SCRATCH:-runs/_scratch/eval_dev}
python -m eval.selfcheck
python -m eval.harness_check --out "$S/harness_check.json" --n_seeds 4 --diffusion_inference_steps 8 \
  --policy_runs "$S/smoke_runs/act_touch_s0:touch" "$S/smoke_runs/diffusion_touch_s0:touch" > "$S/harness_check.log" 2>&1
python -m eval.throughput_estimate --harness "$S/harness_check.json" --out "$S/throughput_estimate_full.json" > /dev/null
python -m eval.throughput_estimate --harness "$S/harness_check.json" --out "$S/throughput_estimate_cut.json" --sigma4_seeds 1 > /dev/null
rm -rf "$S/dryrun"
python -m eval.run_all --dummy --n_episodes 4 --workers 2 --out_dir "$S/dryrun" | tail -n 4
python -m eval.recompute_check --out_dir "$S/dryrun"
# resume: a second invocation must skip every file
python -m eval.run_all --dummy --n_episodes 4 --workers 2 --out_dir "$S/dryrun" | head -n 1
