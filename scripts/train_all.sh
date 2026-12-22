#!/usr/bin/env bash
# Launch the 12 training runs in parallel: {act, diffusion} x {touch, notouch} x seeds {0, 1, 2}.
# usage: scripts/train_all.sh <S_ACT> <S_DP> [THREADS=1]
# Every run of a policy gets the same number of steps; only the observation mode and the seed differ.
# Re-runnable: a run whose results/train/<run>.json exists is skipped; any other run is (re)started
# with --overwrite, so a crashed run can be repeated without touching the finished ones.
set -u
S_ACT="${1:?training steps for ACT}"
S_DP="${2:?training steps for Diffusion Policy}"
THREADS="${3:-1}"
if [ "$S_ACT" -le 0 ] || [ "$S_DP" -le 0 ]; then
  echo "train_all: set S_ACT and S_DP (training steps) first, e.g. make train S_ACT=4000 S_DP=3000" >&2
  exit 2
fi
mkdir -p logs
pids=()
names=()
for policy in act diffusion; do
  if [ "$policy" = act ]; then steps="$S_ACT"; tag=act; else steps="$S_DP"; tag=dp; fi
  for obs in touch notouch; do
    for seed in 0 1 2; do
      run="${policy}_${obs}_s${seed}"
      if [ -f "results/train/${run}.json" ]; then
        echo "skipped $run (results/train/${run}.json exists)"
        continue
      fi
      python -m policies.train --policy "$policy" --obs "$obs" --seed "$seed" --steps "$steps" --threads "$THREADS" \
        --overwrite > "logs/train_${tag}_${obs}_s${seed}.log" 2>&1 &
      pids+=("$!")
      names+=("$run")
      echo "started $run (pid $!, $steps steps)"
    done
  done
done
fail=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    echo "finished ${names[$i]}"
  else
    echo "FAILED   ${names[$i]} (see logs/)"
    fail=$((fail + 1))
  fi
done
echo "training finished: $fail of ${#pids[@]} started run(s) failed"
exit "$fail"
