#!/usr/bin/env bash
# Prepare a machine for hermetic XLA/ROCm builds: user-level changes only, no
# sudo. Idempotent. Self-contained, so it can run on a remote host:
#   ssh <host> bash -s -- [opts] < xla_env_setup.sh
# Run xla_env_check.sh first and after. See dev_tools/README.md.
set -euo pipefail
die() { echo "xla_env_setup.sh: error: $*" >&2; exit 2; }
say() { echo "xla_env_setup.sh: $*" >&2; }

USAGE="usage: xla_env_setup.sh [--repo <dir>] [--no-clone] [--disk-cache[=<GB>]]"
REPO=$HOME/xla-dev-infra CLONE=1 DISK_CACHE=
while [ "$#" -gt 0 ]; do
  case "$1" in
    --repo) REPO=$2; shift ;;
    --repo=*) REPO=${1#*=} ;;
    --no-clone) CLONE= ;;
    --disk-cache) DISK_CACHE=50 ;;
    --disk-cache=*) DISK_CACHE=${1#*=}; DISK_CACHE=${DISK_CACHE%G} ;;
    -h|--help) echo "$USAGE"; exit 0 ;;
    *) die "$USAGE" ;;
  esac
  shift
done

# 1. bazelisk as ~/.local/bin/bazel: it runs the Bazel version each checkout's
#    .bazelversion pins (8.8.2 today; older release branches differ).
BAZELISK_VERSION=v1.31.0
BAZELISK_SHA256=37c6c243a5a0d2cb6a16a74012c108c47ae9eb5c0455251881e66e7f393a4ce1
BIN=$HOME/.local/bin
if command -v bazel >/dev/null; then
  say "bazel: using $(command -v bazel)"
else
  mkdir -p "$BIN"
  tmp=$(mktemp "$BIN/.bazelisk.XXXXXX")
  curl -fsSL -o "$tmp" \
    "https://github.com/bazelbuild/bazelisk/releases/download/$BAZELISK_VERSION/bazelisk-linux-amd64"
  echo "$BAZELISK_SHA256  $tmp" | sha256sum -c --quiet - || { rm -f "$tmp"; die "bazelisk checksum mismatch"; }
  chmod +x "$tmp" && mv "$tmp" "$BIN/bazel"
  say "bazel: installed bazelisk $BAZELISK_VERSION as $BIN/bazel"
  case ":$PATH:" in *":$BIN:"*) ;; *)
    say "add $BIN to PATH in ~/.profile (non-interactive ssh shells read ~/.bashrc only on some distros)" ;;
  esac
fi

# 2. The checkout layout dev_tools expects: ROCm/xla on rocm-dev-infra (this
#    repo's scripts and skills), remotes rocm + upstream, worktrees/ for XLA.
if [ -n "$CLONE" ]; then
  if [ ! -d "$REPO/.git" ]; then
    say "cloning ROCm/xla into $REPO (several GB, takes a while)"
    git clone --origin rocm --branch rocm-dev-infra https://github.com/ROCm/xla.git "$REPO"
  fi
  git -C "$REPO" remote get-url upstream >/dev/null 2>&1 \
    || git -C "$REPO" remote add upstream https://github.com/openxla/xla.git
  git -C "$REPO" fetch -q upstream main
  say "repo: $REPO on $(git -C "$REPO" symbolic-ref -q --short HEAD || echo detached)"
fi

# 3. Opt-in: a disk cache shared by all worktrees, so a new worktree's first
#    local build reuses actions other worktrees already ran. Off by default:
#    remote_test.sh keeps one warm worktree per local one, and downloads are
#    already shared per user by the default repository cache.
MARK="# xla-dev-infra: shared disk cache"
if [ -n "$DISK_CACHE" ] && ! grep -qxF "$MARK" "$HOME/.bazelrc" 2>/dev/null; then
  cat >> "$HOME/.bazelrc" <<EOF
$MARK
common --disk_cache=$HOME/.cache/bazel-disk
common --experimental_disk_cache_gc_max_size=${DISK_CACHE}G
EOF
  say "~/.bazelrc: added the shared disk cache ($HOME/.cache/bazel-disk, ${DISK_CACHE}G cap)"
fi

# 4. What needs root is only reported; run xla_env_check.sh --gpu to see it.
say "done; root-only items (amdgpu driver, render/video groups, AppArmor userns) are not changed here"
