#!/usr/bin/env bash
# Run hlo_eval_tools models on the ROCm RBE GPU pools with a hermetic ROCm.
#   rbe_hlo_eval.sh [--xla <dir|ref>] <all|model[,model...]> [<leaf>...] [-- <bazel args>]
#   rbe_hlo_eval.sh --xla rocm/main all     # every 1-GPU workload (40 leaves)
#   rbe_hlo_eval.sh sdxl,vit inference/1gpu # from the root of an XLA checkout
# --xla is the XLA checkout to build and measure (default: current directory),
# or a git ref, checked out detached into worktrees/<ref> of this repo.
# Environment variables and output: README.md, "On ROCm RBE".
# The body is one { } block, so bash parses it fully before running and editing
# this file during a run cannot break that run.
{
set -euo pipefail
shopt -s nullglob
die() { echo "rbe_hlo_eval.sh: error: $*" >&2; exit 2; }

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
USAGE="usage: rbe_hlo_eval.sh [--xla <dir|ref>] <all|model[,model...]> [<leaf>...] [-- <bazel args>]"
XLA=${XLA_DIR:-.}
case "${1:-}" in
  --xla) [ "$#" -ge 2 ] || die "$USAGE"; XLA=$2; shift 2 ;;
  --xla=*) XLA=${1#*=}; shift ;;
esac
# One run at a time per XLA checkout (it holds bazel-testlogs, the output base
# and the generated repository below). The lock file is the one run_test.sh and
# xla_checkout.sh share. It is fd 9, closed for bazel so its server, which
# outlives the run, does not inherit it.
lock_checkout() {
  mkdir -p "$1/_hlo_eval_rbe"; exec 9>"$1/_hlo_eval_rbe/.lock"
  flock -n 9 || die "another run is using the XLA checkout $1"
}
if [ ! -d "$XLA" ]; then
  # A git ref: (re)use a detached worktree at worktrees/<ref> of this repo.
  repo=$(git -C "$HERE" rev-parse --show-toplevel)
  if [[ "$XLA" == */* ]] && git -C "$repo" remote | grep -qx "${XLA%%/*}"; then
    git -C "$repo" fetch -q "${XLA%%/*}" "${XLA#*/}"
  fi
  sha=$(git -C "$repo" rev-parse -q --verify "$XLA^{commit}") || die "--xla $XLA: no such directory or git ref"
  wt=$repo/worktrees/${XLA//\//-}
  if [ -d "$wt" ]; then
    lock_checkout "$wt"
    git -C "$wt" diff --quiet HEAD || die "$wt has local changes"
    git -C "$wt" checkout -q --detach "$sha"
  else
    git -C "$repo" worktree add -q --detach "$wt" "$sha"
  fi
  XLA=$wt
fi
XLA_DIR=$(realpath "$XLA")
[ -f "$XLA_DIR/build_tools/rocm/rocm_xla_ci.bazelrc" ] ||
  die "$XLA_DIR is not an XLA checkout; run from one or pass --xla <dir|ref>"
[ -e /proc/$$/fd/9 ] || lock_checkout "$XLA_DIR"
XLA_SHA=$(git -C "$XLA_DIR" rev-parse --short=10 HEAD 2>/dev/null || echo nogit)
git -C "$XLA_DIR" diff --quiet HEAD 2>/dev/null || XLA_SHA+=-dirty
REPEATS=${REPEATS:-20} STAT=${STAT:-median} MAX_GPUS=${MAX_GPUS:-1}
NOISY_PCT=${NOISY_PCT:-2} RETRY_NOISY=${RETRY_NOISY:-1}

# FIRST=<model>[,<model>...] runs those models' leaves in their own bazel
# invocation, before everything else, instead of letting Bazel schedule them
# alongside the rest. Bazel gives no ordering control within one invocation, so
# this is the only way to say "run this one on its own first". Use it when a
# leaf behaves differently alone than in a full-suite run -- e.g. gpt_j_6b
# training/2gpu passes in isolation but fails on a pinned host staging buffer
# when run with the others. Results land in the same round as the rest, so the
# summary is unchanged.
FIRST=${FIRST:-}
# ROCm as run_test.sh sets it (tarball: the checkout's rocm_redist.bzl
# default), so both keep local_config_rocm as is in their shared output base.
ROCM_ENV=(--repo_env=ROCM_PATH= --repo_env=TF_ROCM_AMDGPU_TARGETS=gfx950
          --repo_env=TF_ROCM_RBE_MULTI_GPU_POOL=linux_x64_multi4)
# The checkout's default output base, shared with run_test.sh.
STARTUP=()
[ -z "${XLA_OUTPUT_BASE:-}" ] || STARTUP+=(--output_base="$XLA_OUTPUT_BASE")

[ "$#" -ge 1 ] || die "$USAGE"
MODELS=$1; shift
LEAVES=()
while [ "$#" -gt 0 ] && [ "$1" != -- ]; do LEAVES+=("${1%/}"); shift; done
[ "${1:-}" = -- ] && shift

MODEL_DIRS=()
if [ "$MODELS" = all ]; then
  for d in "$HERE"/*/*/; do
    if [ -d "$d/inference" ] || [ -d "$d/training" ]; then MODEL_DIRS+=("${d%/}"); fi
  done
else
  for m in ${MODELS//,/ }; do
    hits=("$HERE"/*/"$m")
    [ "${#hits[@]}" -eq 1 ] && [ -d "${hits[0]}" ] || die "unknown or ambiguous model: $m"
    MODEL_DIRS+=("${hits[0]}")
  done
fi

# One throwaway package per model, one sh_test per leaf, in a repository of
# their own outside the XLA checkout. --inject_repository adds it to the build
# as @hlo_eval_rbe, so XLA stays the root module: its MODULE.bazel, overrides
# and bazelrc configs apply unchanged, and hlo_runner_main keeps the action
# keys of CI's remote cache. The path is fixed per checkout (and covered by its
# lock), so consecutive runs pass Bazel the same flag value.
# The modules are staged under hlo_eval_tools/ so run_hlo_eval.sh names the
# CSVs as it does locally.
REPO=hlo_eval_rbe
REPO_DIR=${XDG_CACHE_HOME:-$HOME/.cache}/hlo_eval_rbe/$(printf '%s' "$XLA_DIR" | md5sum | cut -c1-12)
rm -rf "${REPO_DIR:?}"; mkdir -p "$REPO_DIR"
: > "$REPO_DIR/REPO.bazel"
# @@ is the main repository, the XLA checkout, whatever the repo mapping.
RUNNER=@@//xla/tools/multihost_hlo_runner:hlo_runner_main
TARGETS=() skipped=0
for mdir in "${MODEL_DIRS[@]}"; do
  model=${mdir##*/} rel=${mdir#"$HERE"/}
  pkg=$model
  mkdir -p "$REPO_DIR/$pkg"
  ln -s "$HERE/run_hlo_eval.sh" "$REPO_DIR/$pkg/"
  cat > "$REPO_DIR/$pkg/test.sh" <<'EOF'
#!/usr/bin/env bash
echo "worker: $(cat /proc/sys/kernel/hostname)"
# The worker's GPU partitioning, from amdgpu and KFD sysfs ("?" where absent):
# compute (SPX/DPX/CPX...) and memory (NPS1/NPS2...) partition, CUs, XCCs, VRAM.
part() { cat /sys/class/drm/card*/device/"$1" 2>/dev/null | sort -u | paste -sd/ -; }
gpus=$(awk '$1 == "simd_count" && $2 > 0 { print FILENAME }' \
  /sys/class/kfd/kfd/topology/nodes/*/properties 2>/dev/null)
kfd() { for f in $gpus; do awk "\$1 == \"simd_count\" { s = \$2 } \$1 == \"simd_per_cu\" { c = \$2 }
  \$1 == \"num_xcc\" { x = \$2 } \$1 == \"local_mem_size\" { m = \$2 } END { print $1 }" "$f"; done |
  sort -u | paste -sd/ -; }
cp=$(part current_compute_partition)
echo "device: compute_partition=${cp:-?} memory_partition=$(part current_memory_partition | grep . || echo '?')" \
  "cus=$(kfd 'c ? s / c : "?"' | grep . || echo '?') xcc=$(kfd 'x ? x : "?"' | grep . || echo '?')" \
  "vram_gib=$(kfd 'm ? int(m / 2^30) : "?"' | grep . || echo '?')"
if [ -n "${REQUIRE_PARTITION:-}" ] && [ "${cp^^}" != "${REQUIRE_PARTITION^^}" ]; then
  echo "error: worker compute partition is ${cp:-unknown}, not REQUIRE_PARTITION=$REQUIRE_PARTITION" >&2
  exit 3
fi
export TMPDIR=$TEST_TMPDIR
# $3 is relative to the package, which sits in the runfiles of another repo;
# run_hlo_eval.sh's own rootpath says where.
exec bash "$PWD/$2" "$PWD/$1" "$PWD/${2%/*}/$3" "$TEST_UNDECLARED_OUTPUTS_DIR" "$HLO_EVAL_REPEATS"
EOF
  chmod +x "$REPO_DIR/$pkg/test.sh"
  printf '%s\n' 'load("@rules_shell//shell:sh_test.bzl", "sh_test")' \
    'load("@@//xla/tsl/platform:build_config_root.bzl", "tf_exec_properties")' > "$REPO_DIR/$pkg/BUILD"
  leaves=("${LEAVES[@]}")
  # Every model splits training by device count now; the bare `training` is
  # kept for a model added without that split.
  [ "${#leaves[@]}" -gt 0 ] || leaves=($(cd "$mdir" && echo inference/*gpu training/*gpu training))
  for leaf in "${leaves[@]}"; do
    files=("$mdir/$leaf"/*.txt "$mdir/$leaf"/*.hlo)
    n=$( ((${#files[@]})) && grep -om1 'num_partitions=[0-9]*' "${files[0]}" | cut -d= -f2 || true)
    if [ "${#files[@]}" -eq 0 ] || [ "${n:-1}" -gt "$MAX_GPUS" ]; then skipped=$((skipped + 1)); continue; fi
    mkdir -p "$REPO_DIR/$pkg/hlo_eval_tools/$rel/$leaf"
    ln -s "${files[@]}" "$REPO_DIR/$pkg/hlo_eval_tools/$rel/$leaf/"
    # The leaf's own knobs travel with its modules; run_hlo_eval.sh reads them.
    [ ! -f "$mdir/$leaf/hlo_eval.knobs" ] ||
      ln -s "$mdir/$leaf/hlo_eval.knobs" "$REPO_DIR/$pkg/hlo_eval_tools/$rel/$leaf/"
    tags='"external", "gpu", "requires-gpu-amd", "requires-gpu-rocm", "manual"'
    [ "${n:-1}" -eq 1 ] || tags="$tags, \"multi_gpu\""
    cat >> "$REPO_DIR/$pkg/BUILD" <<EOF

sh_test(
    name = "${leaf//\//_}",
    size = "enormous",
    srcs = ["test.sh"],
    args = ["\$(rootpath $RUNNER)", "\$(rootpath run_hlo_eval.sh)", "hlo_eval_tools/$rel/$leaf"],
    data = ["run_hlo_eval.sh", "$RUNNER"] + glob(["hlo_eval_tools/$rel/$leaf/*"]),
    exec_properties = tf_exec_properties({"tags": [$tags]}),
    tags = [$tags],
)
EOF
    TARGETS+=("@$REPO//$pkg:${leaf//\//_}")
  done
done
[ "${#TARGETS[@]}" -gt 0 ] || die "nothing to run"

# XLA_FLAGS is always set for the test: the build's --action_env=XLA_FLAGS below
# would otherwise reach it.
TEST_ENV=(--test_env=HLO_EVAL_REPEATS="$REPEATS" --test_env=STAT="$STAT"
          --test_env=XLA_FLAGS="${XLA_FLAGS:-}")
for v in CMD_BUFFER ARG_MODE SETTLE_SEC REQUIRE_PARTITION RUNNER_ARGS; do
  [ -z "${!v+x}" ] || TEST_ENV+=(--test_env="$v=${!v}")
done
RESULTS_DIR=$(realpath -m "${RESULTS_DIR:-hlo_eval_results/$XLA_SHA-${MODELS//,/+}-$(date +%Y%m%d-%H%M%S)}")
mkdir -p "$RESULTS_DIR"
DISTRO_URL="rocm_redist.bzl default"
for a in "$@"; do case "$a" in --repo_env=ROCM_DISTRO_URL=*) DISTRO_URL=${a#*_URL=} ;; esac; done
printf '%s\n' "xla: $XLA_DIR @ $XLA_SHA ($(git -C "$XLA_DIR" log -1 --format='%cd %s' --date=short 2>/dev/null || true))" \
  "rocm: $DISTRO_URL" "models: $MODELS ${LEAVES[*]}" \
  "repeats: $REPEATS stat: $STAT max_gpus: $MAX_GPUS bazel args: $*" > "$RESULTS_DIR/run_info.txt"
printf 'rbe_hlo_eval.sh: %s leaves (%s skipped: no modules or > MAX_GPUS=%s GPUs), repeats=%s, stat=%s\n  xla %s @ %s\n  distro %s\n  output_base %s\n' \
  "${#TARGETS[@]}" "$skipped" "$MAX_GPUS" "$REPEATS" "$STAT" "$XLA_DIR" "$XLA_SHA" "$DISTRO_URL" "${XLA_OUTPUT_BASE:-checkout default}" >&2

cd "$XLA_DIR"
# Action envs CI adds and this script would not: the cache busters, normally
# the ones from the /etc/bazel.bazelrc of CI's
# jax-build-ubu24.rocmless@sha256:68854ed30b80 image, and the checkout's
# run_xla_ci_build.sh XLA_FLAGS. They are in every action key, so runs without
# them miss CI's remote cache.
CI_ACTION_ENV=(--action_env=DOCKER_CACHEBUSTER=1785421083634790774
               --host_action_env=DOCKER_HOST_CACHEBUSTER=1785421083906975395)
CI_XLA_FLAGS=$(sed -n 's/.*--action_env=XLA_FLAGS="\([^"]*\)".*/\1/p' \
  build_tools/rocm/run_xla_ci_build.sh | head -1)
[ -z "$CI_XLA_FLAGS" ] || CI_ACTION_ENV+=(--action_env=XLA_FLAGS="$CI_XLA_FLAGS")
# Flags both invocations below must agree on, or the test pass rebuilds instead
# of reusing what the build pass just made.
# No ci_* config: those exist to tag-filter a target pattern, and the targets
# here are listed explicitly. ci_single_gpu only added rocm_base, which
# rocm_ci_hermetic already pulls in via rocm_clang_hermetic.
#
# Buildbarn serves action results whose blobs it then evicts, failing a later
# link with "lost inputs with digests". --rewind_lost_inputs re-runs whatever
# produced the missing output instead of failing the build, which keeps the
# cache usable; refusing cached results outright costs a rebuild every run.
BAZEL_CONFIG=(--config=rocm_ci_hermetic --config="${RBE:-rocm_rbe_dev}"
              --keep_going --color=yes
              --rewind_lost_inputs
              --sandbox_add_mount_pair=/dev/null:/etc/ld.so.cache
              --inject_repository="$REPO=$REPO_DIR"
              --remote_download_minimal
              --remote_download_regex=".*/testlogs/external/[^/]*$REPO/.*")
run_bazel() {
  # The same startup options as run_test.sh, so both use one server.
  #
  # Build first, at full width, then test at --jobs=1. A leaf is a benchmark:
  # two running at once share a worker's host memory, PCIe and power budget,
  # and neither measures cleanly. Serialising a single `bazel test` would
  # serialise its build too, hence the split.
  bazel "${STARTUP[@]}" --bazelrc="$PWD/build_tools/rocm/rocm_xla_ci.bazelrc" build \
    "${BAZEL_CONFIG[@]}" \
    "${ROCM_ENV[@]}" "${CI_ACTION_ENV[@]}" "$@" "${TARGETS_TO_RUN[@]}" 9>&- || return $?
  bazel "${STARTUP[@]}" --bazelrc="$PWD/build_tools/rocm/rocm_xla_ci.bazelrc" test \
    "${BAZEL_CONFIG[@]}" --jobs=1 --test_output=errors \
    --nozip_undeclared_test_outputs --nocache_test_results --test_sharding_strategy=disabled \
    "${TEST_ENV[@]}" \
    "${ROCM_ENV[@]}" "${CI_ACTION_ENV[@]}" "$@" "${TARGETS_TO_RUN[@]}" 9>&-
}
# Copy the targets' test logs to $RESULTS_DIR/<model>/<leaf>/attempts/<round>/.
# Only logs written by this round count: Bazel keeps the previous run's logs of
# tests it did not run (e.g. after a build failure), and those leaves must show
# up as NO_DATA, not as stale timings.
# An injected repository's test logs are under external/<canonical name>, which
# Bazel derives from $REPO; glob for it rather than hardcode its form.
collect() {
  local round=$1 t m l d; shift
  for t; do
    m=${t#@"$REPO"//} l=${t#*:}; m=${m%%:*}
    mkdir -p "$RESULTS_DIR/$m/$l/attempts/$round"
    d=(bazel-testlogs/external/*"$REPO/$m/$l")
    [ "${#d[@]}" -eq 1 ] && [ "${d[0]}/test.log" -nt "$RESULTS_DIR/.round_start" ] || continue
    cp -rf "${d[0]}/test.log" "${d[0]}/test.outputs/." \
      "$RESULTS_DIR/$m/$l/attempts/$round/" 2>/dev/null || true
  done
}

rc=0
FIRST_TARGETS=() REST_TARGETS=("${TARGETS[@]}")
if [ -n "$FIRST" ]; then
  FIRST_TARGETS=() REST_TARGETS=()
  for t in "${TARGETS[@]}"; do
    m=${t#@"$REPO"//}; m=${m%%:*}
    case ",$FIRST," in *",$m,"*) FIRST_TARGETS+=("$t") ;; *) REST_TARGETS+=("$t") ;; esac
  done
  [ "${#FIRST_TARGETS[@]}" -gt 0 ] ||
    echo "rbe_hlo_eval.sh: warning: FIRST=$FIRST matched no model in this run" >&2
fi
if [ "${#FIRST_TARGETS[@]}" -gt 0 ]; then
  echo "rbe_hlo_eval.sh: running first, on their own: ${FIRST_TARGETS[*]}" >&2
  TARGETS_TO_RUN=("${FIRST_TARGETS[@]}")
  touch "$RESULTS_DIR/.round_start"
  run_bazel "$@" || rc=$?
  collect 1 "${FIRST_TARGETS[@]}"
fi
if [ "${#REST_TARGETS[@]}" -gt 0 ]; then
  TARGETS_TO_RUN=("${REST_TARGETS[@]}")
  touch "$RESULTS_DIR/.round_start"
  run_bazel "$@" || rc=$?
  collect 1 "${REST_TARGETS[@]}"
fi
# Rerun leaves whose spread is too wide (failed leaves have no timings).
for ((round = 2; round <= RETRY_NOISY + 1; round++)); do
  python3 -I "$HERE/hlo_eval_summarize.py" "$RESULTS_DIR" "$NOISY_PCT" > /dev/null
  mapfile -t TARGETS_TO_RUN < "$RESULTS_DIR/noisy.txt"
  [ "${#TARGETS_TO_RUN[@]}" -gt 0 ] || break
  echo "rbe_hlo_eval.sh: rerunning noisy leaves: ${TARGETS_TO_RUN[*]}" >&2
  touch "$RESULTS_DIR/.round_start"
  run_bazel "$@" || true
  collect "$round" "${TARGETS_TO_RUN[@]}"
done
python3 -I "$HERE/hlo_eval_summarize.py" "$RESULTS_DIR" "$NOISY_PCT"
echo "results: $RESULTS_DIR" >&2
[ "$rc" -eq 0 ] || echo "rbe_hlo_eval.sh: warning: bazel test failed (exit $rc); leaves without new results are NO_DATA" >&2
exit "$rc"
}
