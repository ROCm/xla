#!/usr/bin/env bash
# Run XLA tests the way ROCm CI does, locally or on RBE. See dev_tools/README.md.
{
set -euo pipefail
die() { echo "run_test.sh: error: $*" >&2; exit 2; }

USAGE="usage: run_test.sh [--xla <dir|ref>] [--config=rocm_rbe_internal|rocm_rbe_dev|rocm_rbe] [--config=ci_*] <targets/bazel args...>"
XLA=.
case "${1:-}" in
  --xla) [ "$#" -ge 2 ] || die "$USAGE"; XLA=$2; shift 2 ;;
  --xla=*) XLA=${1#*=}; shift ;;
  -h|--help) echo "$USAGE"; exit 0 ;;
esac
[ "$#" -ge 1 ] || die "$USAGE"
# A git ref is tested in the worktree xla_checkout.sh creates or reuses for it.
[ -d "$XLA" ] || XLA=$("$(dirname "${BASH_SOURCE[0]}")/xla_checkout.sh" "$XLA") || exit
cd "$XLA"
XLA_DIR=$PWD
RUN_CI=build_tools/rocm/run_xla_ci_build.sh
[ -f "$RUN_CI" ] || die "$XLA_DIR is not an XLA checkout; run from one or pass --xla <dir|ref>"

# One run per worktree (lock shared with rbe_hlo_eval.sh and xla_checkout.sh).
# fd 9 is closed for bazel so its long-lived server does not keep the lock.
mkdir -p _hlo_eval_rbe; exec 9>_hlo_eval_rbe/.lock
flock -n 9 || die "another run is using the XLA checkout $XLA_DIR"

# At most one CI config (optional: selects a CI step's tests by tags) and one
# RBE backend (default: local). Without a CI config the listed targets run.
CI_CONFIG= RBE=
for a in "$@"; do
  case "$a" in
    --config=ci_rocm_cpu|--config=ci_single_gpu|--config=ci_multi_gpu)
      [ -z "$CI_CONFIG" ] || die "pass one CI config, not both $CI_CONFIG and ${a#--config=}"
      CI_CONFIG=${a#--config=} ;;
    --config=rocm_rbe|--config=rocm_rbe_dev|--config=rocm_rbe_internal)
      [ -z "$RBE" ] || die "pass one RBE backend, not both $RBE and ${a#--config=}"
      RBE=${a#--config=} ;;
  esac
done
ARGS=(--config=rocm_ci_hermetic --config=no_flaky)
[ -n "$RBE" ] && ARGS+=(--remote_download_minimal) || RBE=local
# Local runs: one test at a time, unless ci_rocm_cpu selects only deviceless ones.
case "$RBE:$CI_CONFIG" in local:ci_rocm_cpu|rocm_rbe*) ;; *) ARGS+=(--local_test_jobs=1) ;; esac

# The ROCm tarball defaults to the checkout's rocm_redist.bzl.
ARGS+=(--repo_env=ROCM_PATH= --repo_env=TF_ROCM_AMDGPU_TARGETS=gfx950
       --repo_env=TF_ROCM_RBE_MULTI_GPU_POOL=linux_x64_multi4)

# CI runs bazel in the jax-build-ubu24.rocmless@sha256:68854ed30b80 image, whose
# /etc/bazel.bazelrc adds these action envs; they are in every action key, so
# runs without them miss CI's remote cache.
[ "$RBE" = local ] ||
  ARGS+=(--action_env=DOCKER_CACHEBUSTER=1785421083634790774
         --host_action_env=DOCKER_HOST_CACHEBUSTER=1785421083906975395)

SHA=$(git rev-parse --short=10 HEAD 2>/dev/null || echo nogit)
git diff --quiet HEAD 2>/dev/null || SHA+=-dirty
ROCM="rocm_redist.bzl default"
for a in "$@"; do case "$a" in --repo_env=ROCM_DISTRO_URL=*) ROCM=${a#*_URL=} ;; esac; done
printf 'run_test.sh: xla %s @ %s, %s %s, rocm %s\n' "$XLA_DIR" "$SHA" "${CI_CONFIG:-listed targets}" "$RBE" "$ROCM" >&2

# Run the checkout's CI script; older copies' `mkdir -p /tf/pkg` needs root, so
# drop it (in memory).
unset XLA_ROCM_TARGET_PATTERN_FILE  # would switch run_xla_ci_build.sh to bazel-diff mode
bash -c "$(sed '/^mkdir -p \/tf\/pkg$/d' "$RUN_CI")" "$PWD/$RUN_CI" "${ARGS[@]}" "$@" 9>&-
exit
}
