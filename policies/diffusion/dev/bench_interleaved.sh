#!/usr/bin/env bash
# 10 vs 8 DDIM steps, interleaved in one process, 1 thread. Prints load average for context.
set -u
export OMP_NUM_THREADS=1
echo "loadavg before: $(cat /proc/loadavg)"
python policies/diffusion/dev/bench_infer.py --threads 1 --reps 100 --interleave \
  | grep -E '"(obs|10|8|wall|thread_cpu|median_ms|p95_ms|max_ms)"|wrote'
echo "loadavg after: $(cat /proc/loadavg)"
