#!/usr/bin/env bash
# Check that a machine can build and test XLA with the hermetic toolchain and
# hermetic ROCm (--config=rocm_ci_hermetic). Read-only. Self-contained, so it
# can run on a remote host:  ssh <host> bash -s -- [opts] < xla_env_check.sh
# See dev_tools/README.md.
set -uo pipefail

USAGE="usage: xla_env_check.sh [--gpu] [--rbe] [--repo <dir>]"
GPU= RBE= REPO=$HOME/xla-dev-infra
while [ "$#" -gt 0 ]; do
  case "$1" in
    --gpu) GPU=1 ;;
    --rbe) RBE=1 ;;
    --repo) REPO=$2; shift ;;
    --repo=*) REPO=${1#*=} ;;
    -h|--help) echo "$USAGE"; exit 0 ;;
    *) echo "$USAGE" >&2; exit 2 ;;
  esac
  shift
done

FAILS=0
ok()   { printf 'OK    %-14s %s\n' "$1" "$2"; }
warn() { printf 'WARN  %-14s %s\n' "$1" "$2"; }
fail() { printf 'FAIL  %-14s %s\n' "$1" "$2"; FAILS=$((FAILS + 1)); }
ver_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -1)" = "$2" ]; }

printf 'host %s, user %s\n' "$(hostname -f 2>/dev/null || hostname)" "$USER"

# --- Platform. Binaries link against the hermetic glibc 2.35 sysroot
# (SYSROOT_DIST=linux_glibc_2_35) and run on the host, so its glibc must be newer.
arch=$(uname -m)
[ "$arch" = x86_64 ] && ok arch "$arch" || fail arch "$arch (only x86_64 is supported)"
os=$(. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME")
glibc=$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')
if [ -z "$glibc" ]; then fail glibc "not found ($os)"
elif ver_ge "$glibc" 2.35; then ok glibc "$glibc ($os)"
else fail glibc "$glibc < 2.35 ($os): use Ubuntu 22.04+ or the CI rocmless container"
fi

# --- Resources. Rough guides for local builds; an RBE-only host needs far less.
cpus=$(nproc)
mem=$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo)
[ "$cpus" -ge 32 ] && ok cpus "$cpus" || warn cpus "$cpus (a cold local build takes hours; fine for RBE)"
[ "$mem" -ge 64 ] && ok memory "${mem}G" || warn memory "${mem}G (local builds: lower --jobs or --local_resources=memory=...)"

# --- Disk. Measured on a hermetic ROCm checkout (2026-12):
#   clone (.git) ~1G, each worktree checkout ~0.5G;
#   each worktree's Bazel output base ~45G, almost all of it fetched externals
#     (extracted ROCm tarball 24G, hermetic LLVM 12G), also with RBE;
#   repository cache ~30G, once per user (shared by all output bases);
#   build outputs: ~7G for a few test targets, far more for //xla/... locally.
# The minimum is a first build of one worktree, without what already exists;
# the recommendation adds a second worktree and local build outputs (+100G).
# Needs are summed per filesystem, since the three locations may differ.
bazelrc_opt() {  # last value of a ~/.bazelrc option, with ~ and $HOME expanded
  sed -n "s/^[^#]*--$1[= ]\([^ ]*\).*/\1/p" "$HOME/.bazelrc" 2>/dev/null | tail -1 \
    | sed "s|^~|$HOME|; s|\$HOME|$HOME|"
}
existing() { local d=$1; while [ ! -e "$d" ]; do d=$(dirname "$d"); done; echo "$d"; }
used_g() { [ -e "$1" ] && du -s --block-size=1G "$1" 2>/dev/null | cut -f1 || echo 0; }
OUT_ROOT=$(bazelrc_opt output_user_root); OUT_ROOT=${OUT_ROOT:-$HOME/.cache/bazel}
REPO_CACHE=$(bazelrc_opt repository_cache)
REPO_CACHE=${REPO_CACHE:-$OUT_ROOT/_bazel_$USER/cache/repos}
DISK_CACHE_DIR=$(bazelrc_opt disk_cache)
declare -A need_min need_why
add_need() {  # <path> <GB> <why>
  local fs; fs=$(df --output=target "$(existing "$1")" | tail -1)
  need_min[$fs]=$(( ${need_min[$fs]:-0} + $2 )); need_why[$fs]+=" $3 ${2}G,"
}
[ -d "$REPO/.git" ] || add_need "$REPO" 1 clone
add_need "$REPO" 1 worktree
add_need "$OUT_ROOT" 45 output_base
cached=$(used_g "$REPO_CACHE"); [ "$cached" -ge 25 ] || add_need "$REPO_CACHE" $((30 - cached)) repo_cache
for fs in "${!need_min[@]}"; do
  free_g=$(df -BG --output=avail "$fs" | tail -1 | tr -dc 0-9)
  min=${need_min[$fs]} rec=$(( ${need_min[$fs]} + 100 ))
  why="needs${need_why[$fs]%,}"
  if [ "$free_g" -lt "$min" ]; then fail disk "${free_g}G free on $fs < ${min}G minimum ($why)"
  elif [ "$free_g" -lt "$rec" ]; then warn disk "${free_g}G free on $fs: enough for one worktree; ${rec}G for local builds and a second worktree ($why)"
  else ok disk "${free_g}G free on $fs ($why)"
  fi
done
if [ -n "$DISK_CACHE_DIR" ]; then
  cap=$(bazelrc_opt experimental_disk_cache_gc_max_size | tr -dc 0-9)
  free_g=$(df -BG --output=avail "$(existing "$DISK_CACHE_DIR")" | tail -1 | tr -dc 0-9)
  msg="$DISK_CACHE_DIR: $(used_g "$DISK_CACHE_DIR")G used, cap ${cap:-none}G, ${free_g}G free"
  if [ -z "$cap" ] || [ "$cap" -gt "$free_g" ]; then
    warn disk_cache "$msg (it grows on local builds; lower --experimental_disk_cache_gc_max_size)"
  else ok disk_cache "$msg"
  fi
fi

# --- Tools. Bazel fetches compilers, sysroot, Python deps and ROCm itself;
# repository rules still call host python3 (find_rocm_config.py), git, tar.
for t in git python3 curl tar gzip unzip; do
  p=$(command -v "$t") && ok "$t" "$p" || fail "$t" "not on PATH"
done
if p=$(command -v bazel); then
  v=$(cd / && USE_BAZEL_VERSION=8.8.2 bazel --version 2>/dev/null | head -1)
  case "$v" in
    *8.8.2*) ok bazel "$p (bazelisk: honours .bazelversion)" ;;
    *) warn bazel "$p is not bazelisk (got '${v:-no output}'); XLA pins .bazelversion" ;;
  esac
else
  fail bazel "not on PATH; xla_env_setup.sh installs bazelisk as ~/.local/bin/bazel"
fi

# --- Bazel sandbox. linux-sandbox needs unprivileged user namespaces; Ubuntu
# 24.04's AppArmor default blocks them and Bazel falls back to a weaker sandbox.
if unshare --user --map-root-user true 2>/dev/null; then ok sandbox "user namespaces available"
else warn sandbox "no unprivileged user namespaces (kernel.apparmor_restrict_unprivileged_userns=$(sysctl -n kernel.apparmor_restrict_unprivileged_userns 2>/dev/null || echo ?))"
fi
nofile=$(ulimit -n)
[ "$nofile" -ge 65536 ] 2>/dev/null && ok nofile "$nofile" || warn nofile "$nofile (raise to 65536+ if Bazel reports 'Too many open files')"

# --- Network. Every host the cold fetch needs (see bazel_downloader.cfg).
for url in https://github.com https://mirror.bazel.build https://storage.googleapis.com \
           https://bcr.bazel.build https://files.pythonhosted.org https://dev.repo.amd.com; do
  if curl -sS -o /dev/null --max-time 15 -I "$url" 2>/dev/null; then ok net "$url"
  else fail net "$url unreachable${HTTPS_PROXY:+ (HTTPS_PROXY=$HTTPS_PROXY)}"
  fi
done

# --- RBE backends (optional). All Buildbarn ones need the AMD network.
if [ -n "$RBE" ]; then
  curl -sS -o /dev/null --max-time 15 https://token.bb-rbe.amd.com/ 2>/dev/null \
    && ok rbe_internal "token.bb-rbe.amd.com reachable" \
    || warn rbe_internal "token.bb-rbe.amd.com unreachable (not on the AMD network?)"
  missing=
  for f in /data/bb-rbe-client.crt /data/bb-rbe-client.key /data/bb-rbe-ca.crt; do
    [ -r "$f" ] || missing+=" $f"
  done
  [ -z "$missing" ] && ok rbe_dev "client certificates present" || warn rbe_dev "missing:$missing"
  [ -r /data/temp-rbe-cert.crt ] && [ -r /data/temp-rbe-cert.key ] \
    && ok rbe_engflow "client certificate present" || warn rbe_engflow "/data/temp-rbe-cert.{crt,key} missing"
fi

# --- GPU (optional). Hermetic ROCm brings the whole user space; the host needs
# only the amdgpu kernel driver and access to /dev/kfd and /dev/dri.
if [ -n "$GPU" ]; then
  if [ -d /sys/module/amdgpu ]; then ok amdgpu "kernel driver loaded"
  else fail amdgpu "kernel driver not loaded (needs amdgpu-dkms or an in-tree amdgpu)"
  fi
  if [ -r /dev/kfd ] && [ -w /dev/kfd ]; then ok kfd "/dev/kfd accessible"
  else fail kfd "/dev/kfd missing or not accessible (add $USER to groups render,video)"
  fi
  rd=$(ls /dev/dri/renderD* 2>/dev/null | head -1)
  [ -n "$rd" ] && [ -w "$rd" ] && ok dri "$(ls /dev/dri/renderD* | wc -l) render nodes" \
    || fail dri "no accessible /dev/dri/renderD* (groups: $(id -nG))"
  # gfx_target_version: 90500 -> gfx950, 90402 -> gfx942 (decimal major/minor/step).
  gfx=$(awk '/gfx_target_version/ && $2 > 0 {
          printf "gfx%d%x%x\n", int($2/10000), int($2/100)%100, $2%100 }' \
        /sys/class/kfd/kfd/topology/nodes/*/properties 2>/dev/null | sort | uniq -c | xargs)
  [ -n "$gfx" ] && ok gpus "$gfx" || warn gpus "no GPU nodes in /sys/class/kfd topology"
fi

# --- Checkout (optional). The layout dev_tools expects: a clone of ROCm/xla on
# rocm-dev-infra, remotes rocm + upstream, XLA worktrees under worktrees/.
if [ -d "$REPO/.git" ]; then
  b=$(git -C "$REPO" symbolic-ref -q --short HEAD || echo detached)
  r=$(git -C "$REPO" remote | xargs)
  case " $r " in *" rocm "*" upstream "*|*" upstream "*" rocm "*) rok=1 ;; *) rok= ;; esac
  [ "$b" = rocm-dev-infra ] && [ -n "$rok" ] && ok repo "$REPO ($b; remotes: $r)" \
    || warn repo "$REPO is on '$b' with remotes '$r' (want rocm-dev-infra; rocm, upstream)"
else
  warn repo "$REPO missing; xla_env_setup.sh clones it"
fi

echo "$FAILS failed check(s)"
[ "$FAILS" -eq 0 ]
