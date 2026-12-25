#!/usr/bin/env bash
# batch.sh RUN FOOTAGE_DIR: reference pass (10% level) for every clip of the run that has no result yet.
# JOBS=n sets how many clips are worked on at once (default 4).
[[ $# == 2 ]] || { echo "usage: scripts/batch.sh RUN FOOTAGE_DIR" >&2; exit 1; }
footage=$(realpath "$2") || exit 1
cd "$(dirname "$0")/.." || exit 1
clips=$(uv run scripts/sets.py "$1") || exit 1
export footage r=out/$1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir -p "$r/logs" "$r/reference"
one() { [[ -s $r/reference/$1/summary.json ]] && return 0
  timeout 240 uv run python -Bu scripts/run_latency.py "$footage/$1.MP4" "$r/reference" 0.1 > "$r/logs/$1-reference.log" 2>&1; echo "$1 exit $?"; }
export -f one
xargs -P "${JOBS:-4}" -I{} bash -c 'one {}' <<< "$clips"
