#!/usr/bin/env bash
# End-to-end smoke test of the current diffusion config through the shared launcher and
# the inference wrapper, on the synthetic datasets: 30 steps each for touch and no-touch,
# then PolicyRunner timing on both checkpoints. Scratch runs only.
set -u
export OMP_NUM_THREADS=1
python policies/diffusion/dev/check_cli_args.py | tail -n 2 || exit 1
for obs in touch notouch; do
  python -m policies.train --policy diffusion --obs "$obs" --seed 0 --steps 30 --threads 1 \
    --dataset_root "data/lerobot/_synth_${obs}" --run_name "_dp_smoke_${obs}" 2>&1 | grep -E '^\[train\]' | tail -n 1
  grep -E '"(num_inference_steps|noise_scheduler_type|n_obs_steps|horizon|n_action_steps)"' \
    "runs/_scratch/_dp_smoke_${obs}/checkpoints/last/pretrained_model/config.json"
done
echo "loadavg: $(cat /proc/loadavg)"
for obs in touch notouch; do
  python policies/diffusion/dev/bench_infer.py --threads 1 --reps 40 --obs "$obs" \
    --run_dir "runs/_scratch/_dp_smoke_${obs}" --out "bench_infer_runner_${obs}_8steps.json" \
    | grep -E '"(median_ms|p95_ms|max_ms|mean_per_control_step_ms|num_inference_steps|obs)"|chunk_step|queued_step|wrote'
done
echo "loadavg: $(cat /proc/loadavg)"
