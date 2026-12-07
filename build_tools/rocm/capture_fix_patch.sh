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
# Known limitation: a path that is already untracked in the baseline (an
# overlay file) always reports as `??` in `git status --short`, whether its
# content is later touched or not - if a fix genuinely edits one of those
# same paths, this script won't notice. That's an intentionally narrow gap:
# a real nightly-failure fix has no legitimate reason to touch this
# pipeline's own tooling, and `validate_proposed_fix.sh` / `claude_apply_
# patch.yml` independently reject a patch touching `AGENTS.md`/`.claude/`
# regardless of how it was captured.
#
# Usage:
#   capture_fix_patch.sh snapshot <snapshot_out_file>
#     Writes the current `git status --porcelain=v1` to <snapshot_out_file>.
#     Call this once, before any fix is applied - claude_issue_triage.yml
#     does this immediately after its own checkout+overlay steps, before
#     Claude Code starts.
#   capture_fix_patch.sh diff <snapshot_file> <patch_out_file>
#     Compares the current working tree against <snapshot_file> and writes a
#     patch of only the newly-touched paths to <patch_out_file>. Marks any
#     brand-new file with `git add -N` first so it's captured as a new-file
#     addition, then `git reset`s it back out - the working tree is left
#     exactly as it was when this was called, nothing staged or committed.

set -uo pipefail

usage() {
  echo "Usage: $0 snapshot <out_file> | $0 diff <snapshot_file> <patch_out_file>" >&2
  exit 1
}

[ $# -ge 2 ] || usage
MODE="$1"

case "$MODE" in
  snapshot)
    git status --porcelain=v1 > "$2"
    ;;
  diff)
    SNAPSHOT_FILE="$2"
    PATCH_OUT="${3:-}"
    [ -n "$PATCH_OUT" ] || usage
    if [ ! -f "$SNAPSHOT_FILE" ]; then
      echo "Error: ${SNAPSHOT_FILE} not found - was 'snapshot' run first?" >&2
      exit 1
    fi

    CURRENT=$(mktemp)
    BASELINE_PATHS=$(mktemp)
    CURRENT_PATHS=$(mktemp)
    trap 'rm -f "$CURRENT" "$BASELINE_PATHS" "$CURRENT_PATHS"' EXIT

    git status --porcelain=v1 > "$CURRENT"
    # Porcelain v1 format is "XY PATH" - two status chars, one space, then
    # the path - so column 4 onward is the path itself.
    cut -c4- "$SNAPSHOT_FILE" | sort -u > "$BASELINE_PATHS"
    cut -c4- "$CURRENT" | sort -u > "$CURRENT_PATHS"

    mapfile -t TOUCHED < <(comm -13 "$BASELINE_PATHS" "$CURRENT_PATHS")
    if [ "${#TOUCHED[@]}" -eq 0 ]; then
      echo "Error: no paths changed relative to the snapshot - nothing to capture" >&2
      exit 1
    fi

    # Only a path that's genuinely new (untracked, '??' in the *current*
    # status) needs -N - applying it to an already-tracked, modified or
    # deleted path instead stages that change, which moves it out of a
    # later plain `git diff` (unstaged) and silently drops it from the
    # patch.
    mapfile -t NEW_FILES < <(grep '^??' "$CURRENT" | cut -c4- | sort -u | comm -12 - <(printf '%s\n' "${TOUCHED[@]}" | sort -u))

    if [ "${#NEW_FILES[@]}" -gt 0 ]; then
      git add -N -- "${NEW_FILES[@]}"
    fi
    git diff -- "${TOUCHED[@]}" > "$PATCH_OUT"
    if [ "${#NEW_FILES[@]}" -gt 0 ]; then
      git reset -- "${NEW_FILES[@]}" >/dev/null
    fi
    ;;
  *)
    usage
    ;;
esac
