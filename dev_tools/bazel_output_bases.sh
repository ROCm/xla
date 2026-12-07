#!/usr/bin/env bash
# List, stop and delete Bazel output bases by worktree. See dev_tools/README.md.
set -euo pipefail
die() { echo "bazel_output_bases.sh: error: $*" >&2; exit 2; }

USAGE="usage: bazel_output_bases.sh list [--no-size]
       bazel_output_bases.sh stop <worktree name|path|output base>
       bazel_output_bases.sh delete <worktree name|path|output base> [--yes]"
ROOT=${BAZEL_CACHE_ROOT:-$HOME/.cache/bazel}

# Output bases: the default ones (md5 of the workspace path) and any others
# directly under $ROOT (e.g. XLA_OUTPUT_BASE). Each has a DO_NOT_BUILD_HERE
# file naming the last workspace that used it.
all_bases() {
  local d
  for d in "$ROOT"/_bazel_"$USER"/* "$ROOT"/*; do
    [ -f "$d/DO_NOT_BUILD_HERE" ] && echo "$d"
  done
  return 0
}
workspace() { cat "$1/DO_NOT_BUILD_HERE"; }

# PID of the base's live server, if any. server.pid.txt outlives a killed
# server, so check the PID is alive and still runs from this base.
server_pid() {
  local pid
  pid=$(cat "$1/server/server.pid.txt" 2>/dev/null) || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -qF "$1/" || return 1
  echo "$pid"
}

# PIDs of clients holding the base's lock (a command is running), and of
# run_test.sh / rbe_hlo_eval.sh runs holding the checkout's lock.
busy_pids() {
  local ob=$1 ws srv p
  ws=$(workspace "$ob")
  srv=$(server_pid "$ob" || true)
  for p in $(fuser "$ob/lock" "$ws/_hlo_eval_rbe/.lock" 2>/dev/null); do
    [ "$p" = "$srv" ] || echo -n "$p "
  done
}

# Resolve an argument to output bases: an output base path or directory name,
# a workspace path, or a worktree name (last component of the workspace path).
resolve() {
  local arg=$1 ob ws path=
  [ -e "$arg" ] && path=$(realpath "$arg")
  for ob in $(all_bases); do
    ws=$(workspace "$ob")
    if [ "$ob" = "$path" ] || [ "$(basename "$ob")" = "$arg" ] ||
       [ "$ws" = "$path" ] || [ "$(basename "$ws")" = "$arg" ]; then
      echo "$ob"
    fi
  done
}

human() { numfmt --to=iec --suffix=B "$(( $1 * 1024 ))"; }
free_kb() { df -k --output=avail "$ROOT" | tail -1 | tr -d ' '; }

cmd_list() {
  local size=1 ob ws pid busy state last sz
  case "${1:-}" in --no-size) size=0 ;; "") ;; *) die "$USAGE" ;; esac
  local bases; bases=$(all_bases)
  [ -n "$bases" ] || { echo "no output bases under $ROOT"; return; }
  # du over millions of runfiles symlinks takes minutes per base: run them in
  # parallel, and skip live servers (their sizes change under du).
  tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
  if [ "$size" = 1 ]; then
    for ob in $bases; do
      server_pid "$ob" >/dev/null || (du -sk "$ob" 2>/dev/null | cut -f1 > "$tmp/$(basename "$ob")") &
    done
    wait
  fi
  printf '%-48s %-7s %-16s %-14s %s\n' OUTPUT_BASE SIZE LAST_USE SERVER WORKSPACE
  for ob in $bases; do
    ws=$(workspace "$ob")
    [ -d "$ws" ] || ws+=" (gone)"
    state=down
    pid=$(server_pid "$ob") && state=up:$pid
    busy=$(busy_pids "$ob")
    [ -z "$busy" ] || state+=" busy"
    last=$(date -r "$ob/command.log" '+%F %H:%M' 2>/dev/null || date -r "$ob" '+%F %H:%M')
    sz=-
    [ ! -s "$tmp/$(basename "$ob")" ] || sz=$(human "$(cat "$tmp/$(basename "$ob")")")
    printf '%-48s %-7s %-16s %-14s %s\n' "${ob#"$ROOT"/}" "$sz" "$last" "$state" "$ws"
  done
  echo "disk: $(human "$(free_kb)") free on $(df --output=target "$ROOT" | tail -1)"
}

# Stop a base's server by PID; `bazel shutdown` with other startup options
# would first start a new server.
stop_base() {
  local ob=$1 pid busy i
  busy=$(busy_pids "$ob")
  [ -z "$busy" ] || die "$ob is in use by PID(s) $busy; stop that run first"
  pid=$(server_pid "$ob") || { echo "$ob: no server running"; return 0; }
  kill "$pid"
  for i in $(seq 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  kill -0 "$pid" 2>/dev/null && kill -9 "$pid"
  echo "$ob: stopped server $pid"
}

# Sets BASES; fails if nothing matches.
matches() {
  BASES=$(resolve "$1")
  [ -n "$BASES" ] || die "no output base for '$1' (see: bazel_output_bases.sh list --no-size)"
}

cmd_stop() {
  [ "$#" -eq 1 ] || die "$USAGE"
  local ob
  matches "$1"
  for ob in $BASES; do stop_base "$ob"; done
}

cmd_delete() {
  local arg= yes=0 a ob ws before kb
  for a in "$@"; do
    case "$a" in --yes) yes=1 ;; -*) die "$USAGE" ;; *) [ -z "$arg" ] || die "$USAGE"; arg=$a ;; esac
  done
  [ -n "$arg" ] || die "$USAGE"
  local targets=() wss=()
  matches "$arg"
  for ob in $BASES; do targets+=("$ob"); wss+=("$(workspace "$ob")"); done
  if [ "$yes" = 0 ]; then
    printf 'would stop the server of and delete:\n'; printf '  %s\n' "${targets[@]}"
    echo "rerun with --yes to do it"
    return 0
  fi
  before=$(free_kb)
  for ob in "${targets[@]}"; do
    stop_base "$ob"
    # Bazel leaves read-only directories behind.
    chmod -R u+w "$ob" && rm -rf "$ob"
    echo "$ob: deleted"
  done
  kb=$(( $(free_kb) - before ))
  echo "freed $(human "$(( kb > 0 ? kb : 0 ))"), $(human "$(free_kb)") free now"
  for ws in $(printf '%s\n' "${wss[@]}" | sort -u); do
    [ -d "$ws" ] || continue
    local br repo
    br=$(git -C "$ws" symbolic-ref -q --short HEAD || true)
    repo=$(dirname "$(git -C "$ws" rev-parse --path-format=absolute --git-common-dir)")
    echo "to retire the worktree too (with the user's OK):"
    echo "  git -C $repo worktree remove $ws"
    [ -z "$br" ] || echo "  git -C $repo branch -D $br   # only if not pushed or in a PR"
    echo "  git -C $repo worktree prune"
  done
}

case "${1:-}" in
  list) shift; cmd_list "$@" ;;
  stop) shift; cmd_stop "$@" ;;
  delete) shift; cmd_delete "$@" ;;
  -h|--help) echo "$USAGE" ;;
  *) die "$USAGE" ;;
esac
