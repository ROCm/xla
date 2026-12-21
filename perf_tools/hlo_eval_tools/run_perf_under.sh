#!/usr/bin/env bash
#
# run_perf_under.sh - `bazel run --run_under` shim for run_perf.sh.
#
# Invoked once per device count by the nightly
# (.github/workflows/rocm_xla_perf_nightly.yml), which sets HLO_EVAL_GPUS.
#
# Usage:
#   bazel run -c opt <flags> \
#     --run_under=/abs/path/to/run_perf_under.sh \
#     //xla/tools/multihost_hlo_runner:hlo_runner_main
#
# Bazel appends the binary it just built *after* the --run_under command's own
# arguments, so the runner arrives here as $1 and run_perf.sh's
# <gpus> <runner> <results-dir> [num_repeats] order cannot be expressed directly.
# This shim reorders them, which also keeps the hlo_runner_main path out of the
# workflow entirely: no reconstructing it from `bazel info output_base`.
#
# The results dir and repeat count come from the environment rather than from
# the --run_under string, because Bazel splits that string on whitespace.
#
#   HLO_EVAL_OUT       Output dir for the per-model CSVs. Required, and must be
#                      absolute: `bazel run` starts the command in the runfiles
#                      tree, not in the directory bazel was invoked from.
#   HLO_EVAL_REPEATS   Executions per module (default 20).
#   HLO_EVAL_GPUS      Device count: 1, 2, 4 or 8 (default 1).

set -uo pipefail

die() { echo "error: $*" >&2; exit 2; }

[ "$#" -ge 1 ] || die "no binary passed; use this only as a --run_under command"
[ -n "${HLO_EVAL_OUT:-}" ] || die "HLO_EVAL_OUT is not set"
case "$HLO_EVAL_OUT" in
  /*) ;;
  *) die "HLO_EVAL_OUT must be an absolute path: $HLO_EVAL_OUT" ;;
esac

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

exec "$HERE/run_perf.sh" "${HLO_EVAL_GPUS:-1}" "$1" "$HLO_EVAL_OUT" "${HLO_EVAL_REPEATS:-20}"
