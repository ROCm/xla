#!/usr/bin/env bash
# Stage this tool's Bazel package into an XLA checkout as _rocm_latency_rbe/,
# so it can be built and run on the ROCm RBE pools with dev_tools/run_test.sh.
# See README.md, "Running on RBE with Bazel".
#
#   stage_bazel_pkg.sh [--xla <dir|ref>] [--pkg <name>]
#
# --xla is the XLA checkout to stage into (default: current directory), or a
# git ref, checked out into the worktree dev_tools/xla_checkout.sh creates or
# reuses for it. Sources are symlinked, so editing them here is enough; rerun
# this script after adding or removing a file.
set -euo pipefail
die() { echo "stage_bazel_pkg.sh: error: $*" >&2; exit 2; }

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
USAGE="usage: stage_bazel_pkg.sh [--xla <dir|ref>] [--pkg <name>]"
XLA=${XLA_DIR:-.} PKG=_rocm_latency_rbe
while [ "$#" -gt 0 ]; do
  case "$1" in
    --xla) [ "$#" -ge 2 ] || die "$USAGE"; XLA=$2; shift 2 ;;
    --xla=*) XLA=${1#*=}; shift ;;
    --pkg) [ "$#" -ge 2 ] || die "$USAGE"; PKG=$2; shift 2 ;;
    --pkg=*) PKG=${1#*=}; shift ;;
    -h|--help) echo "$USAGE"; exit 0 ;;
    *) die "$USAGE" ;;
  esac
done

# A git ref is staged into the worktree xla_checkout.sh creates or reuses.
[ -d "$XLA" ] || XLA=$("$HERE/../../dev_tools/xla_checkout.sh" "$XLA") || exit
XLA_DIR=$(cd "$XLA" && pwd)
[ -f "$XLA_DIR/build_tools/rocm/run_xla_ci_build.sh" ] ||
  die "$XLA_DIR is not an XLA checkout; run from one or pass --xla <dir|ref>"

rm -rf "${XLA_DIR:?}/$PKG"
mkdir -p "$XLA_DIR/$PKG"
ln -s "$HERE/rocm_latency_check_tool.cpp" "$HERE/rbe_test.sh" "$HERE/validate.sh" "$XLA_DIR/$PKG/"
# Copied, not symlinked: Bazel reads a package's BUILD before resolving labels.
cp "$HERE/BUILD.bazel" "$XLA_DIR/$PKG/BUILD"

cat >&2 <<EOF
staged: $XLA_DIR/$PKG (targets //$PKG:latency_check_1gpu, :latency_check_2gpu, :latency_check_4gpu, :latency_check_8gpu, :validate)

run it on RBE:
  dev_tools/run_test.sh --xla $XLA_DIR --config=rocm_rbe_internal \\
    //$PKG:latency_check_1gpu --test_output=all --nocache_test_results \\
    --remote_download_regex='.*/testlogs/$PKG/.*'
EOF
