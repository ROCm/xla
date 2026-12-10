#!/usr/bin/env bash
# Test the local XLA checkout, including uncommitted changes, on a remote host:
# snapshot the working tree into a commit, push it over ssh, check it out in
# the remote's worktree of the same name and run run_test.sh there.
# See dev_tools/README.md.
set -euo pipefail
die() { echo "remote_test.sh: error: $*" >&2; exit 2; }

USAGE="usage: remote_test.sh --host <ssh host> [--repo <remote dir>] [--name <worktree>] [run_test.sh args...]"
HOST= RREPO=xla-dev-infra NAME=
while [ "$#" -gt 0 ]; do
  case "$1" in
    --host) HOST=$2; shift 2 ;;  --host=*) HOST=${1#*=}; shift ;;
    --repo) RREPO=$2; shift 2 ;; --repo=*) RREPO=${1#*=}; shift ;;
    --name) NAME=$2; shift 2 ;;  --name=*) NAME=${1#*=}; shift ;;
    -h|--help) echo "$USAGE"; exit 0 ;;
    *) break ;;
  esac
done
[ -n "$HOST" ] || die "$USAGE"
TOP=$(git rev-parse --show-toplevel 2>/dev/null) || die "run from an XLA checkout"
[ -f "$TOP/build_tools/rocm/run_xla_ci_build.sh" ] || die "$TOP is not an XLA checkout"
NAME=${NAME:-$(basename "$TOP")}
# Remote paths are relative to the remote home unless absolute.
SSH=(ssh -o BatchMode=yes)

# 1. Snapshot: HEAD plus tracked changes and untracked, non-ignored files, as
#    a commit object. Uses a copy of the index, so the index, stash and
#    branches are untouched. Run outputs that are not gitignored stay out.
idx=$(mktemp)
cp "$(git -C "$TOP" rev-parse --git-path index)" "$idx"
GIT_INDEX_FILE=$idx git -C "$TOP" add -A -- . ':(exclude)_hlo_eval_rbe' \
  ':(exclude)execution_log.binpb.zst' ':(exclude)bazel-*'
tree=$(GIT_INDEX_FILE=$idx git -C "$TOP" write-tree)
rm -f "$idx"
head=$(git -C "$TOP" rev-parse HEAD)
if [ "$tree" = "$(git -C "$TOP" rev-parse "HEAD^{tree}")" ]; then
  sha=$head
else
  sha=$(git -C "$TOP" commit-tree "$tree" -p "$head" -m "remote_test.sh snapshot of $TOP")
  echo "remote_test.sh: uncommitted changes: $(git -C "$TOP" diff --shortstat "$head" "$sha")" >&2
fi

# 2. Push only the objects the remote lacks, to a private ref that keeps them
#    from being garbage-collected. A stale remote clone makes this push
#    upstream history too; `git fetch --all` there keeps it small.
GIT_SSH_COMMAND="${SSH[*]}" git -C "$TOP" push -q -f "$HOST:$RREPO" "$sha:refs/remote-test/$NAME" \
  || die "push to $HOST:$RREPO failed (passwordless ssh? xla_env_setup.sh run there?)"

# 3. Move the remote worktree (created on first use, then reused so its Bazel
#    output base stays warm) to the snapshot and run the tests there, with a
#    login shell for PATH (~/.local/bin/bazel). No arguments: sync only.
q() { printf '%q ' "$@"; }
cmd="cd $(q "$RREPO") && wt=\$(dev_tools/xla_checkout.sh $sha $(q "$NAME")) && echo \"remote_test.sh: $HOST:\$wt @ ${sha:0:10}\" >&2"
[ "$#" -gt 0 ] && cmd+=" && dev_tools/run_test.sh --xla \"\$wt\" $(q "$@")"
tty=(); [ -t 0 ] && tty=(-t)  # interactive: Ctrl-C stops the remote bazel
exec "${SSH[@]}" "${tty[@]}" "$HOST" "bash -lc $(q "$cmd")"
