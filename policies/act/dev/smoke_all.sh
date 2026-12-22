#!/usr/bin/env bash
# Development smoke runs on the synthetic datasets: scratch outputs only (runs/_scratch/).
# Usage: bash policies/act/dev/smoke_all.sh [steps]
set -u
STEPS="${1:-30}"
mkdir -p logs
rc_all=0
for spec in "act notouch" "diffusion touch" "diffusion notouch"; do
  set -- $spec
  name="_smoke_${1}_${2}"
  python -m policies.train --policy "$1" --obs "$2" --seed 0 --steps "$STEPS" --threads 1 \
    --dataset_root "data/lerobot/_synth_${2}" --run_name "$name" > "logs/${name}.log" 2>&1
  rc=$?
  echo "$name rc=$rc"
  grep -E "^\[train\] (done|split)" "logs/${name}.log" || tail -n 15 "logs/${name}.log"
  [ "$rc" -ne 0 ] && rc_all=1
done
exit $rc_all
