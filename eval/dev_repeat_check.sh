#!/usr/bin/env bash
# Development check: the same (run, sigma, eval seed) must give an identical
# record when the evaluation is repeated with the episodes split across workers
# differently (chunk size 10, then 1). Uses the smoke checkpoints copied by
# eval/dev_smoke_runs.sh; nothing is written to results/.
# The simulator, controller, policy and expert sources are fingerprinted before
# and after, so a difference caused by a code change in between is not mistaken
# for nondeterminism. Extra arguments go to eval.run_all (e.g. --runs 'act_*').
# Scratch folder: $SCRATCH (default runs/_scratch/eval_dev).
set -uo pipefail
S=${SCRATCH:-runs/_scratch/eval_dev}
fingerprint() { cat sim/*.py control/*.py policies/*.py expert/*.py | md5sum | cut -d' ' -f1; }
before=$(fingerprint)
rm -rf "$S/repeat_a" "$S/repeat_b"
python -m eval.run_all --runs_dir "$S/smoke_runs" --out_dir "$S/repeat_a" --n_episodes 4 --workers 2 --chunk 10 "$@" 2>&1 | grep -v "Loading weights" | tail -n 2
python -m eval.run_all --runs_dir "$S/smoke_runs" --out_dir "$S/repeat_b" --n_episodes 4 --workers 2 --chunk 1 "$@" 2>&1 | grep -v "Loading weights" | tail -n 2
after=$(fingerprint)
python -m eval.dev_diff_records "$S/repeat_a" "$S/repeat_b" | tail -n 12
status=${PIPESTATUS[0]}
if [ "$status" -ne 0 ] && [ "$before" != "$after" ]; then
  echo "SOURCES CHANGED DURING THE CHECK: the differences are not conclusive"; exit 3
fi
echo "source fingerprint before/after: $before / $after"
exit "$status"
