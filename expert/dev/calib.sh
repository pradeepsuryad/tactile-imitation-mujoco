#!/bin/bash
# Centre-of-pressure calibration check: known offsets, sigma = 0, touch bias off.
for shift in "3 0" "-3 0" "0 3" "0 -3" "2 2" "-4 3"; do
  python -m expert.dev.trace --seed 20000 --sigma_mm 0 --shift_mm $shift --max_steps 90 --every 0 "$@" | tail -1
done
