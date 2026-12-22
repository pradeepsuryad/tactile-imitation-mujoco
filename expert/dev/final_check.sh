#!/bin/bash
# Final expert measurements on the tuning seeds with the default parameters, then a small
# generation run. Usage: bash expert/dev/final_check.sh <scratch_dir>
set -e -o pipefail
out="${1:?scratch dir}"
mkdir -p "$out"
python -m expert.evaluate --n_episodes 50 --sigma_mm 2 --workers 2 --out "$out/final_sigma2.json"
python -m expert.evaluate --n_episodes 50 --sigma_mm 4 --workers 2 --out "$out/final_sigma4.json"
python -m expert.evaluate --n_episodes 50 --sigma_mm 2 --workers 2 --action_noise_mm 0.3 --out "$out/final_sigma2_noise03.json"
python -m expert.generate --n_episodes 50 --sigma_mm 2 --workers 3 --out data/raw/
python -m expert.dev.npz_check data/raw
