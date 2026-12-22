#!/usr/bin/env bash
# Usage: run_logged.sh <log-name> <command...>
# Runs the command from the repo root, writes all output to
# $SCRATCH_OUT/<log-name>.log (default runs/_scratch/diffusion_dev) and prints only its
# last 60 lines.
set -u
out_dir="${SCRATCH_OUT:-runs/_scratch/diffusion_dev}"
export SCRATCH_OUT="$out_dir"
mkdir -p "$out_dir"
name="$1"
shift
"$@" >"$out_dir/$name.log" 2>&1
rc=$?
tail -n 60 "$out_dir/$name.log"
echo "[run_logged] exit code $rc, log $out_dir/$name.log"
exit $rc
