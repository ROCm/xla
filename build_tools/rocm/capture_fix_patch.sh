#!/usr/bin/env bash
# Copyright 2026 The OpenXLA Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
#
# Deterministic replacement for asking an agent to enumerate, by hand, every
# path its own fix touched (what patch-handoff/SKILL.md step 1,
# analyze-and-propose-fix's Step 2C, and respond-to-mention's Step 2 used to
# ask for). A `git status` snapshot taken right after checkout + this
# pipeline's own tooling overlay (claude_issue_triage.yml's own steps, before
# Claude Code even starts) already captures everything in the working tree
# that isn't the fix: the untracked rocm-dev-infra overlay files
# (.github/workflows/..., build_tools/rocm/..., ci-metrics/, debug_tools/,
# perf-metrics/, perf_tools/, scaling_book/), the `.claude/skills` symlink
# replaced by a real directory, and anything else already dirty for reasons
# unrelated to the fix. Diffing a later `git status` against that baseline
# isolates exactly what changed because of the fix, with no agent
# bookkeeping required - confirmed in production (ROCm/xla#1720) that asking
# the agent to enumerate paths by hand is error-prone: a bare
# `git diff`/`git add -A` picked up unrelated deletions more than once
# despite explicit instructions not to.
#
# A path that is already untracked in the baseline (an overlay file)
# always reports as `??` in `git status --short`, whether its content is
# later touched or not - a plain status diff alone can't notice an
# in-place edit to one of those same paths. That's fine for a
# nightly-failure fix (analyze-and-propose-fix, respond-to-mention), which
# has no legitimate reason to touch this pipeline's own tooling anyway -
# `validate_proposed_fix.sh`/`claude_apply_patch.yml` independently reject
# a patch touching `AGENTS.md`/`.claude/` regardless of how it was
# captured. It is NOT fine for `respond-to-issue`, which can legitimately
# target `rocm-dev-infra` - the orphan branch that owns these exact overlay
# paths for real - so `diff`'s optional third argument below exists
# specifically for that case.
#
# Every `git status` call below passes `--untracked-files=all`: without
# it, git collapses an entirely-untracked directory into one `?? dirname/`
# line instead of listing the files inside - most of the overlay's own
# directories (ci-metrics/, debug_tools/, perf-metrics/, perf_tools/,
# scaling_book/, and often build_tools/rocm/ itself) don't exist on `main`
# at all, so they'd otherwise collapse this way and defeat both the
# overlay-edit check above and ordinary new-file detection for anything
# created inside one of them.
#
# Known scratch directory `debug_tools/claude_scratch/` is always excluded
# from the touched-path set below, regardless of whether the calling skill
# remembered to delete it before capturing - every skill that debugs via
# gdb/ad hoc wrapper targets (see the `gpu-debugging` skill) writes
# throwaway files there, and because it sits inside the overlay's own
# `debug_tools/` (untracked, not git-ignored, not in the baseline), it
# would otherwise show up as "new files" and get folded straight into the
# patch - which the validation/apply job would then actually apply.
# Residual risk, not mechanically closed: an ad hoc scratch file created
# somewhere else entirely (a loose top-level script, say) looks exactly
# like a real new file this script has no way to tell apart - the calling
# skill cleaning up *before* calling `diff`, not merely "by the end", is
# what actually has to prevent that (see rocm-build-safety's own note).
#
# Usage:
#   capture_fix_patch.sh snapshot <snapshot_out_file>
#     Writes the current `git status --porcelain=v1 --untracked-files=all` to <snapshot_out_file>.
#     Call this once, before any fix is applied - claude_issue_triage.yml
#     does this immediately after its own checkout+overlay steps, before
#     Claude Code starts.
#   capture_fix_patch.sh diff <snapshot_file> <patch_out_file> [<overlay_sha_file>]
#     Compares the current working tree against <snapshot_file> and writes a
#     patch of only the newly-touched paths to <patch_out_file>. Marks any
#     brand-new file with `git add -N` first so it's captured as a new-file
#     addition, then `git reset`s it back out - the working tree is left
#     exactly as it was when this was called, nothing staged or committed.
#
#     <overlay_sha_file> (optional): a file containing the exact commit the
#     rocm-dev-infra overlay was populated from (claude_issue_triage.yml
#     writes this right after its own overlay fetch, before anything else
#     can move FETCH_HEAD). When given, every baseline-untracked path is
#     also checked for an in-place edit *or deletion* by comparing it
#     against `git show <that commit>:<path>` - a path that exists there
#     and now differs (or is gone from disk entirely) gets a unified diff
#     (or a `/dev/null`-target deletion diff) appended to the patch (plain
#     `diff -u`, not `git diff`: there is no shared history between this
#     checkout and that commit to diff against via the index, since
#     rocm-dev-infra is a disjoint orphan branch).

set -uo pipefail

usage() {
  echo "Usage: $0 snapshot <out_file> | $0 diff <snapshot_file> <patch_out_file> [<overlay_sha_file>]" >&2
  exit 1
}

# Always excluded from the touched-path set - see the header comment above
# for why.
SCRATCH_PATH_PATTERN='^debug_tools/claude_scratch/'

[ $# -ge 2 ] || usage
MODE="$1"

case "$MODE" in
  snapshot)
    git status --porcelain=v1 --untracked-files=all > "$2"
    ;;
  diff)
    SNAPSHOT_FILE="$2"
    PATCH_OUT="${3:-}"
    OVERLAY_SHA_FILE="${4:-}"
    [ -n "$PATCH_OUT" ] || usage
    if [ ! -f "$SNAPSHOT_FILE" ]; then
      echo "Error: ${SNAPSHOT_FILE} not found - was 'snapshot' run first?" >&2
      exit 1
    fi

    CURRENT=$(mktemp)
    BASELINE_PATHS=$(mktemp)
    CURRENT_PATHS=$(mktemp)
    trap 'rm -f "$CURRENT" "$BASELINE_PATHS" "$CURRENT_PATHS"' EXIT

    git status --porcelain=v1 --untracked-files=all > "$CURRENT"
    # Porcelain v1 format is "XY PATH" - two status chars, one space, then
    # the path - so column 4 onward is the path itself.
    cut -c4- "$SNAPSHOT_FILE" | sort -u > "$BASELINE_PATHS"
    cut -c4- "$CURRENT" | sort -u > "$CURRENT_PATHS"

    mapfile -t TOUCHED < <(comm -13 "$BASELINE_PATHS" "$CURRENT_PATHS" | grep -vE "$SCRATCH_PATH_PATTERN")

    # Overlay files edited in place, or deleted: untracked ('??') in the
    # baseline snapshot, so a plain status diff alone can't see a content
    # change there (still '??' either way), and a deletion of a never-
    # tracked path leaves no status line at all for either snapshot to
    # differ on - neither shows up in TOUCHED above. Only checked when the
    # caller actually passed an overlay commit - this is skipped entirely,
    # with no behavior change, for analyze-and-propose-fix/respond-to-mention,
    # which never pass one.
    OVERLAY_EDITS=()
    OVERLAY_DELETIONS=()
    if [ -n "$OVERLAY_SHA_FILE" ] && [ -s "$OVERLAY_SHA_FILE" ]; then
      OVERLAY_SHA=$(cat "$OVERLAY_SHA_FILE")
      while IFS= read -r path; do
        [ -n "$path" ] || continue
        git cat-file -e "${OVERLAY_SHA}:${path}" 2>/dev/null || continue
        if [ -f "$path" ]; then
          if ! diff -q <(git show "${OVERLAY_SHA}:${path}") "$path" >/dev/null 2>&1; then
            OVERLAY_EDITS+=("$path")
          fi
        else
          OVERLAY_DELETIONS+=("$path")
        fi
      done < <(grep '^??' "$SNAPSHOT_FILE" | cut -c4- | grep -vE "$SCRATCH_PATH_PATTERN")
    fi

    if [ "${#TOUCHED[@]}" -eq 0 ] && [ "${#OVERLAY_EDITS[@]}" -eq 0 ] && [ "${#OVERLAY_DELETIONS[@]}" -eq 0 ]; then
      echo "Error: no paths changed relative to the snapshot - nothing to capture" >&2
      exit 1
    fi

    # Only a path that's genuinely new (untracked, '??' in the *current*
    # status) needs -N - applying it to an already-tracked, modified or
    # deleted path instead stages that change, which moves it out of a
    # later plain `git diff` (unstaged) and silently drops it from the
    # patch.
    NEW_FILES=()
    if [ "${#TOUCHED[@]}" -gt 0 ]; then
      mapfile -t NEW_FILES < <(grep '^??' "$CURRENT" | cut -c4- | sort -u | comm -12 - <(printf '%s\n' "${TOUCHED[@]}" | sort -u))
    fi

    if [ "${#NEW_FILES[@]}" -gt 0 ]; then
      git add -N -- "${NEW_FILES[@]}"
    fi
    : > "$PATCH_OUT"
    if [ "${#TOUCHED[@]}" -gt 0 ]; then
      git diff -- "${TOUCHED[@]}" >> "$PATCH_OUT"
    fi
    if [ "${#NEW_FILES[@]}" -gt 0 ]; then
      git reset -- "${NEW_FILES[@]}" >/dev/null
    fi

    # Overlay-only paths have no shared history with this checkout to diff
    # against via the index (rocm-dev-infra is a disjoint orphan branch),
    # so each gets its own plain unified diff instead of a `git diff`
    # section - `git apply`/`patch -p1` both accept this format too.
    for path in "${OVERLAY_EDITS[@]}"; do
      diff -u --label "a/${path}" --label "b/${path}" \
        <(git show "${OVERLAY_SHA}:${path}") "$path" >> "$PATCH_OUT"
    done
    # Same idea, but against /dev/null on the "after" side - the
    # conventional plain-diff way to represent a deletion, which `git
    # apply` recognizes the same as a git-format "deleted file" hunk
    # (verified: a patch built exactly this way applies cleanly and
    # removes the file).
    for path in "${OVERLAY_DELETIONS[@]}"; do
      diff -u --label "a/${path}" --label "/dev/null" \
        <(git show "${OVERLAY_SHA}:${path}") /dev/null >> "$PATCH_OUT"
    done
    # `diff -q`/`diff -u` above all exit non-zero simply because their
    # inputs differ (unlike `git diff`, which exits 0 regardless unless
    # asked for `--exit-code`) - without this, that "differ" status would
    # otherwise leak out as this script's own exit code on an entirely
    # successful capture.
    exit 0
    ;;
  *)
    usage
    ;;
esac
