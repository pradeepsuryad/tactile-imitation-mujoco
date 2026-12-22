#!/usr/bin/env bash
# Times PolicyRunner.act on the two 200-step benchmark checkpoints (1 thread), touch and
# no-touch interleaved twice so that background load on the shared machine averages out.
set -u
export OMP_NUM_THREADS=1
ls -la runs/_scratch/_dp_bench200_touch/checkpoints/
ls runs/_scratch/_dp_bench200_touch/checkpoints/last/pretrained_model/
for rep in a b; do
  for obs in touch notouch; do
    python policies/diffusion/dev/bench_infer.py --threads 1 --reps 40 --obs "$obs" \
      --run_dir "runs/_scratch/_dp_bench200_${obs}" --out "bench_infer_runner_${obs}_${rep}.json" \
      | grep -E '"(median_ms|p95_ms|max_ms|mean_per_control_step_ms|num_inference_steps|obs)"|chunk_step|queued_step|wrote'
  done
done
