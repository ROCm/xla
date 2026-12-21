#!/usr/bin/env bash
#
# run_perf.sh - run the inference + training perf passes (run_inference.sh +
# run_training.sh) at one device count, tar up the resulting CSV dir, and print
# a TSV summary.
#
#   run_perf.sh 1 <runner> results-1gpu
#   run_perf.sh 2 <runner> results-2gpu
#   run_perf.sh 4 <runner> results-4gpu
#   run_perf.sh 8 <runner> results-8gpu
#
# Usage:
#   run_perf.sh <gpus> <hlo_runner_main> <results-dir> [num_repeats]
#
#   <gpus>             1, 2, 4 or 8.
#   <hlo_runner_main>  Path to the built multihost_hlo_runner binary.
#   <results-dir>      Output dir for the per-model CSVs (created if missing).
#   [num_repeats]      Executions per module (default 20); forwarded as-is.
#
# Produces:
#   <results-dir>/*.csv   one CSV per model/leaf
#   <results-dir>.tar     tar of <results-dir>, for copying between machines
#   <results-dir>.tsv     TSV: model  leaf  module  duration_ms (also on stdout)
#
# Use a different <results-dir> per device count: the CSVs are named after the
# leaf (…_inference_8gpu.csv, …_training_8gpu.csv), so sharing one directory
# across counts works but mixes them in a single tar/TSV.
#
# RESUME=1 (default, set by the underlying tools) skips leaves whose CSV
# already exists, so re-running after a partial/failed pass is safe.

set -uo pipefail

die() { echo "error: $*" >&2; exit 2; }

[ "$#" -ge 3 ] || die "usage: $(basename "$0") <gpus> <hlo_runner_main> <results-dir> [num_repeats]"
GPUS=$1
RUNNER=$2
OUT=$3
REPEATS=${4:-20}

case "$GPUS" in 1|2|4|8) ;; *) die "gpus must be 1, 2, 4 or 8 (got '$GPUS')" ;; esac

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

[ -x "$RUNNER" ] || die "runner not found or not executable: $RUNNER"

mkdir -p "$OUT"

"$HERE/run_inference.sh" "$GPUS" "$RUNNER" "$OUT" "$REPEATS"

"$HERE/run_training.sh" "$GPUS" "$RUNNER" "$OUT" "$REPEATS"

TAR="${OUT%/}.tar"
tar -cf "$TAR" "$OUT"
echo "packed $OUT -> $TAR" >&2

# Emit a TSV summary: model  leaf  module  duration_ms
# Each CSV is named <model>_<leaf>.csv (leaf = inference_<N>gpu |
# training_<N>gpu, or a bare training_ for a model still held flat) and holds
# one header row of module names plus one data row of durations, e.g.:
#   Datetime,module_0087.jit__prefill_jit....txt,module_2266.jit__generate_jit....txt
#   2026-07-31 16:28:51, 24.52ms, 25.89ms
{
  printf 'model\tleaf\tmodule\tduration_ms\n'
  for csv in "$OUT"/*.csv; do
    [ -e "$csv" ] || continue
    base=$(basename "$csv" .csv)
    case "$base" in
      *_inference_[0-9]*gpu) leaf=inference_${base##*_inference_}
                             model=${base%_inference_*} ;;
      *_training_[0-9]*gpu)  leaf=training_${base##*_training_}
                             model=${base%_training_*} ;;
      *_training)            leaf=training; model=${base%_training} ;;
      *)                     leaf=unknown;  model=$base ;;
    esac

    IFS=',' read -r -a headers < <(head -1 "$csv")
    IFS=',' read -r -a values  < <(tail -n 1 "$csv")
    for i in "${!headers[@]}"; do
      [ "$i" -eq 0 ] && continue   # skip Datetime column
      module=$(echo "${headers[$i]}" | xargs | grep -oE '^module_[0-9]+')
      duration=$(echo "${values[$i]:-}" | xargs | sed 's/ms$//')
      [ -n "$duration" ] || continue
      printf '%s\t%s\t%s\t%s\n' "$model" "$leaf" "$module" "$duration"
    done
  done
} | tee "${OUT%/}.tsv"

exit 0
