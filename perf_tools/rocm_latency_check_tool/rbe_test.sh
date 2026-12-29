#!/usr/bin/env bash
# On-worker wrapper for the BUILD.bazel sh_test targets. Not meant to be run by
# hand: Bazel passes the binary (and validate.sh) as rootpaths, relative to the
# runfiles directory the test starts in.
#
#   rbe_test.sh bench    <binary> [<default flags>...]
#   rbe_test.sh validate <binary> <validate.sh>
#
# bench appends $LATENCY_FLAGS after the target's default flags, so a run can
# override any of them (--test_env=LATENCY_FLAGS="--duration-sec 120"), and
# writes the CSV to the test's undeclared outputs. HIP runtime variables
# (DEBUG_HIP_DYNAMIC_QUEUES, GPU_MAX_HW_QUEUES, ...) come from --test_env.
set -uo pipefail

[ "$#" -ge 2 ] || { echo "rbe_test.sh: usage: rbe_test.sh bench|validate <binary> [args...]" >&2; exit 2; }
MODE=$1 BIN=$PWD/$2
shift 2

# Which machine and GPU partitioning produced these numbers ("?" where absent):
# compute (SPX/DPX/CPX...) and memory (NPS1/NPS2...) partition, CUs, XCCs, VRAM.
part() { cat /sys/class/drm/card*/device/"$1" 2>/dev/null | sort -u | paste -sd/ -; }
gpus=$(awk '$1 == "simd_count" && $2 > 0 { print FILENAME }' \
  /sys/class/kfd/kfd/topology/nodes/*/properties 2>/dev/null)
kfd() { for f in $gpus; do awk "\$1 == \"simd_count\" { s = \$2 } \$1 == \"simd_per_cu\" { c = \$2 }
  \$1 == \"num_xcc\" { x = \$2 } \$1 == \"local_mem_size\" { m = \$2 } END { print $1 }" "$f"; done |
  sort -u | paste -sd/ -; }
echo "worker: $(cat /proc/sys/kernel/hostname)"
echo "device: gpus=$(echo "$gpus" | grep -c .) compute_partition=$(part current_compute_partition | grep . || echo '?')" \
  "memory_partition=$(part current_memory_partition | grep . || echo '?')" \
  "cus=$(kfd 'c ? s / c : "?"' | grep . || echo '?') xcc=$(kfd 'x ? x : "?"' | grep . || echo '?')" \
  "vram_gib=$(kfd 'm ? int(m / 2^30) : "?"' | grep . || echo '?')"

export TMPDIR=${TEST_TMPDIR:-/tmp}

# The worker has no ROCm install: libamdhip64.so and the rest ride in as test
# inputs (:rocm_runtime_libs). The binary's rpath is relative to its runfiles,
# so point the loader at whatever directory they actually landed in.
rocm_lib=$(find .. -maxdepth 4 -name 'libamdhip64.so*' -printf '%h\n' 2>/dev/null | head -1)
if [ -n "$rocm_lib" ]; then
  export LD_LIBRARY_PATH="$rocm_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  echo "rocm libs: $rocm_lib"
else
  echo "rbe_test.sh: warning: no libamdhip64.so in the runfiles" >&2
fi

if [ "$MODE" = validate ]; then
  [ "$#" -ge 1 ] || { echo "rbe_test.sh: validate needs the validate.sh path" >&2; exit 2; }
  echo "run: validate.sh $BIN"
  exec bash "$PWD/$1" "$BIN"
fi

ARGS=("$@")
# Unquoted on purpose: LATENCY_FLAGS is a flag string, not a single argument.
[ -z "${LATENCY_FLAGS:-}" ] || ARGS+=(${LATENCY_FLAGS})
name=${TEST_TARGET:-}; name=${name##*:}; name=${name:-rocm_latency_check}
if [ -n "${TEST_UNDECLARED_OUTPUTS_DIR:-}" ]; then
  ARGS+=(--csv "$TEST_UNDECLARED_OUTPUTS_DIR/$name.csv")
  [ -z "${LATENCY_LABEL:-}" ] || ARGS+=(--label "$LATENCY_LABEL")
fi

echo "run: rocm_latency_check_tool ${ARGS[*]}"
# Line-buffered: the tool's stdout is a pipe here, so without this a crash
# costs the last block of its output - including the report it just printed.
if command -v stdbuf >/dev/null; then
  stdbuf -oL -eL "$BIN" "${ARGS[@]}"
else
  "$BIN" "${ARGS[@]}"
fi
