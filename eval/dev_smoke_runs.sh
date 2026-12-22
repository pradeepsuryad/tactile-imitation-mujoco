#!/usr/bin/env bash
# Development check: run the evaluation harness on the small smoke checkpoints
# through the real PolicyRunner code path. Copies them into a scratch runs
# folder under grid-style names; nothing is written to results/.
# Scratch folder: $SCRATCH (default runs/_scratch/eval_dev).
set -euo pipefail
S=${SCRATCH:-runs/_scratch/eval_dev}
mkdir -p "$S/smoke_runs"
for pair in "_smoke_act_touch:act_touch_s0" "_smoke_act_notouch:act_notouch_s0" \
            "_smoke_diffusion_touch:diffusion_touch_s0" "_smoke_diffusion_notouch:diffusion_notouch_s0"; do
  src="runs/_scratch/${pair%%:*}"; dst="$S/smoke_runs/${pair##*:}"
  if [ -d "$src" ] && [ ! -d "$dst" ]; then cp -r "$src" "$dst"; fi
done
du -sh "$S/smoke_runs"
python -m eval.run_all --runs_dir "$S/smoke_runs" --out_dir "$S/smoke_eval" --n_episodes 4 --workers 2 "$@"
python -m eval.recompute_check --out_dir "$S/smoke_eval"
