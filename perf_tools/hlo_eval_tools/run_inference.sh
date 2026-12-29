#!/usr/bin/env bash
#
# run_inference.sh - profile the inference leaves (`*/*/inference/<N>gpu`) of
# every model at one device count, via run_hlo_eval.sh.
#
# run_hlo_eval.sh reads the partition count out of each module and supplies
# `--num_partitions=N --use_spmd_partitioning --use_shardy_partitioner` plus
# HIP_VISIBLE_DEVICES=0..N-1 itself, so nothing extra is needed here; this
# script only selects the leaves. Those three flags matter: without
# `--use_spmd_partitioning` the modules run unpartitioned, with every device
# executing the whole thing (see the README's "Collected results").
#
# Usage:
#   run_inference.sh <gpus> <hlo_runner_main> <out> [num_repeats]
#
#   <gpus>             1, 2, 4 or 8.
#   <hlo_runner_main>  Path to the built multihost_hlo_runner binary.
#   <out>              Output dir (one CSV per model) or a .csv path.
#   [num_repeats]      Executions per module (default 20); forwarded to run_hlo_eval.sh.
#
# RESUME=1 (default) skips leaves whose CSV already exists, so the pass is
# restartable. Leaves are run smallest-HLO first so SDXL / SD1.5 land last.
#
# Note: gemma3_4b's 8-GPU inference modules are a modified gemma3-4b
# (`base_num_kv_heads=8`, MHA) because stock gemma3-4b's 4 KV heads cannot be
# sharded 8 ways; they are not comparable with its 1/2/4-GPU numbers.

set -uo pipefail

die() { echo "error: $*" >&2; exit 2; }

[ "$#" -ge 3 ] || die "usage: $(basename "$0") <gpus> <hlo_runner_main> <out> [num_repeats]"
GPUS=$1
RUNNER=$2
OUT=$3
REPEATS=${4:-20}

case "$GPUS" in 1|2|4|8) ;; *) die "gpus must be 1, 2, 4 or 8 (got '$GPUS')" ;; esac
[ -x "$RUNNER" ] || die "runner not found or not executable: $RUNNER"

# Resolve this script's directory so the HLO tree is found regardless of CWD.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# Same approximation run_hlo_eval.sh uses, so the warning matches what it does.
if [ "$GPUS" -gt 1 ]; then
  NGPU=$(ls -d /dev/dri/renderD* 2>/dev/null | wc -l)
  [ "$NGPU" -gt 0 ] || NGPU=8
  [ "$GPUS" -le "$NGPU" ] ||
    echo "WARN: asked for ${GPUS} GPUs but only ~${NGPU} visible; leaves will likely fail" >&2
fi

# Collect every <N>-GPU inference leaf, skipping empty ones.
leaves=()
for leaf in "$HERE"/*/*/inference/"${GPUS}"gpu; do
  files=("$leaf"/*.txt)
  [ -e "${files[0]}" ] && leaves+=("$leaf")
done

[ "${#leaves[@]}" -gt 0 ] || die "no inference/${GPUS}gpu leaves found under $HERE"

# Sort leaves by total HLO byte size (ascending) so the biggest run last.
mapfile -t leaves < <(
  for leaf in "${leaves[@]}"; do
    sz=$(du -sb "$leaf" | cut -f1)
    printf '%s\t%s\n' "$sz" "$leaf"
  done | sort -n | cut -f2-
)

echo "profiling ${#leaves[@]} ${GPUS}-GPU inference leaves -> $OUT"

total=${#leaves[@]}
n=0
fail=0
for leaf in "${leaves[@]}"; do
  n=$((n + 1))
  echo "=== [$n/$total] $leaf ==="
  # Drop the runner's glog / allocator noise; keep only the per-repeat timing
  # lines ("## Execution time, file=... duration=...ns"). Combine stderr+stdout
  # so both streams are filtered; PIPESTATUS[0] preserves the run's exit code.
  RESUME=${RESUME:-1} \
  "$HERE/run_hlo_eval.sh" "$RUNNER" "$leaf" "$OUT" "$REPEATS" 2>&1 \
    | grep --line-buffered -E 'Execution time|FAIL|WARN|skip|error'
  [ "${PIPESTATUS[0]}" -eq 0 ] || fail=1
done

exit "$fail"
