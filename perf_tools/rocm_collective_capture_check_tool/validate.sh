#!/usr/bin/env bash
#
# validate.sh - regression-validation harness for rocm_collective_capture_check_tool.
#
# Runs the SAME tool binary in the topologies and RCCL paths XLA uses and prints one verdict
# row per arm. RCCL / HIP *runtime* settings (e.g. RCCL_MSCCL_ENABLE) are set in front of the
# binary as an env prefix, never as tool flags.
#
# Usage:
#   ./validate.sh [path-to-binary]      # default: ./rocm_collective_capture_check_tool
#   ITERS=50 ./validate.sh ./tool       # override measured captures per collective
#   NUM_GPUS=4 ./validate.sh ./tool     # override rank count (default: all visible GPUs)
#
# To check another ROCm version, point LD_LIBRARY_PATH at its libamdhip64 / librccl (the
# banner prints the HIP runtime and RCCL versions that actually loaded), or build one binary
# per version. Exit code: 0 when every arm passes, 1 otherwise.
#
set -uo pipefail

BIN="${1:-./rocm_collective_capture_check_tool}"
ITERS="${ITERS:-20}"
NUM_GPUS="${NUM_GPUS:-}"

if [[ ! -x "$BIN" ]]; then
  echo "error: '$BIN' not found or not executable" >&2
  echo "usage: $0 [path-to-rocm_collective_capture_check_tool]" >&2
  exit 1
fi

COMMON=(--iters "$ITERS")
[[ -n "$NUM_GPUS" ]] && COMMON+=(--num-gpus "$NUM_GPUS")
status=0
banner_shown=0

# run <row-label> <env-prefix> <tool-args...>
run() {
  local label="$1"; shift
  local envp="$1"; shift
  local out rc
  out=$(env $envp "$BIN" "${COMMON[@]}" "$@" 2>&1)
  rc=$?
  if [[ $banner_shown -eq 0 ]]; then
    grep -E '^  (device|HIP|RCCL|topology) ' <<<"$out" | sed 's/^/  /'
    banner_shown=1
  fi
  local streams
  streams=$(awk '/streams created during captures/ {s += $6} END {print s + 0}' <<<"$out")
  printf "  %-34s : rc=%d streams_created=%-6s %s\n" "$label" "$rc" "$streams" \
    "$(grep -E '^Summary:|^CRASH|^HANG|stream counting : NOT' <<<"$out" | tr -s ' ' | tr '\n' ' ')"
  [[ $rc -ne 0 ]] && status=1
}

echo "binary : $BIN"
echo "config : ${ITERS} measured captures per collective"
echo

# ---------------------------------------------------------------------------
# Usage case: RCCL creates a HIP stream for every captured collective.
#
# RCCL releases whose ncclStreamAdvanceToEvent creates a temporary stream while a launch is
# being captured make every capture pay a hipStreamCreate + hipStreamDestroy; XLA re-captures
# collectives in command buffers, so the cost lands on every step. A fixed RCCL creates no
# stream while capturing a single-stream launch (ROCm/rocm-systems#14118).
#
# Arms: XLA's two single-host layouts (one process driving every GPU, one process per GPU),
# RCCL's ordinary launch path for every collective (MSCCL off: on some GPU counts RCCL routes
# allreduce / alltoall through MSCCL, which bypasses the path under test), and several
# collectives in one capture, as in an XLA command buffer.
# ---------------------------------------------------------------------------
echo "== RCCL stream creation during graph capture =="
run "1 process, thread per GPU"        ""                    --procs threads
run "1 process per GPU"                ""                    --procs fork
run "MSCCL off (ordinary launch path)" "RCCL_MSCCL_ENABLE=0" --procs threads
run "2 collectives per capture"        ""                    --procs threads --ops-per-capture 2
echo
if [[ $status -eq 0 ]]; then
  echo "All arms pass: no HIP stream is created while capturing collectives."
else
  echo "At least one arm failed. streams_created > 0 means this RCCL creates HIP streams"
  echo "inside graph capture; rerun that arm alone to see the per-collective breakdown."
fi

# ---------------------------------------------------------------------------
# Add more usage cases below by copying the block above. Keep runtime settings as the env
# prefix, not as tool flags.
# ---------------------------------------------------------------------------
exit $status
