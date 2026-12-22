#!/bin/bash
# Re-validate the expert on the current scene (tuning seeds 20000..20049, never the evaluation
# seeds): sigma 2 mm noise off, sigma 2 mm with 0.3 mm action noise, sigma 4 mm noise off.
# One process at a time. Usage: bash expert/dev/revalidate.sh <scratch_dir> <tag> [--set name=value ...]
set -e -o pipefail
out="${1:?scratch dir}"
tag="${2:?tag}"
shift 2
mkdir -p "$out"
python -m expert.dev.revalidate --sigma_mm 2 --action_noise_mm 0.3 --workers 2 --out "$out/${tag}_sigma2_noise03.json" "$@"
python -m expert.dev.revalidate --sigma_mm 2 --action_noise_mm 0.0 --workers 2 --out "$out/${tag}_sigma2.json" "$@"
python -m expert.dev.revalidate --sigma_mm 4 --action_noise_mm 0.0 --workers 2 --out "$out/${tag}_sigma4.json" "$@"
