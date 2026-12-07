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
# Applies a validated set of root-cause-duplicate matches (see
# collect_duplicate_candidates.sh): for each match, marks that failure's
# own (already created) issue as a likely duplicate - a comment, a label,
# and a retitle - and drops it from the set of failures still headed for a
# full debug run. Never closes or edits either issue's body; never touches
# an issue with no match at all.
#
# Usage: apply_duplicate_matches.sh <new_failures_json_file> \
#          <claude_matches_json_file> <valid_refs_json_file> <ci_repo>
#
# Args:
#   new_failures_json_file: the JSON array produced by
#     collect_claude_debug_targets.sh (each element has issue_number,
#     job_name, step_name, plus the rest of that script's target shape).
#   claude_matches_json_file: the raw text Claude produced - expected to be
#     a JSON array of {signature, matched_issue_number, reason}, but
#     treated as untrusted input (reset to "no matches" if it doesn't
#     parse).
#   valid_refs_json_file: {"signatures": [...], "issue_numbers": [...]} from
#     collect_duplicate_candidates.sh - the only signatures/issue numbers
#     this script will ever act on.
#   ci_repo: repository hosting the issues, "owner/repo".
#
# Output:
#   The filtered new_failures array (matches removed) on stdout, in the
#   exact same shape collect_claude_debug_targets.sh produces - feed this
#   straight into the same `strategy.matrix.include` the unfiltered array
#   would have gone to. Diagnostics on stderr.
#
# Exit codes:
#   0: Success (including "no matches to apply")
#   1: Error

set -euo pipefail

if [ $# -ne 4 ]; then
    echo "Usage: $0 <new_failures_json_file> <claude_matches_json_file> <valid_refs_json_file> <ci_repo>" >&2
    exit 1
fi

NEW_FAILURES_FILE="$1"
MATCHES_FILE="$2"
VALID_REFS_FILE="$3"
CI_REPO="$4"

LABEL="rocm-infra-duplicate-root-cause"

NEW_FAILURES=$(cat "$NEW_FAILURES_FILE")
VALID_REFS=$(cat "$VALID_REFS_FILE")

# Claude's output is untrusted free text until proven otherwise - if it
# isn't a well-formed JSON array, treat it as "no matches" rather than
# failing the whole run over a malformed response.
RAW_MATCHES=$(cat "$MATCHES_FILE")
if ! printf '%s' "$RAW_MATCHES" | jq -e 'type == "array"' >/dev/null 2>&1; then
    echo "Warning: duplicate-check output was not a JSON array, treating as no matches:" >&2
    printf '%s\n' "$RAW_MATCHES" >&2
    RAW_MATCHES='[]'
fi

# Keep only entries whose signature and matched_issue_number are both
# something collect_duplicate_candidates.sh actually offered as input -
# never act on a hallucinated reference.
VALID_MATCHES=$(printf '%s' "$RAW_MATCHES" | jq -c --argjson refs "$VALID_REFS" '
    [.[] | select(
        (.signature as $s | $refs.signatures | index($s) != null) and
        (.matched_issue_number as $n | $refs.issue_numbers | index($n) != null)
    )]
')
MATCH_COUNT=$(printf '%s' "$VALID_MATCHES" | jq 'length')
echo "${MATCH_COUNT} validated duplicate match(es) to apply." >&2

if [ "$MATCH_COUNT" -eq 0 ]; then
    printf '%s\n' "$NEW_FAILURES"
    exit 0
fi

gh label create "$LABEL" --repo "$CI_REPO" --force \
    --color cfd3d7 --description "Likely the same root cause as another open rocm-infra-error issue" \
    >/dev/null 2>&1 \
    || echo "Warning: could not create/update label $LABEL" >&2

MATCHED_SIGNATURES='[]'

printf '%s' "$VALID_MATCHES" | jq -c '.[]' | while IFS= read -r MATCH; do
    SIGNATURE=$(printf '%s' "$MATCH" | jq -r '.signature')
    MATCHED_ISSUE=$(printf '%s' "$MATCH" | jq -r '.matched_issue_number')
    REASON=$(printf '%s' "$MATCH" | jq -r '.reason')

    THIS_ISSUE=$(printf '%s' "$NEW_FAILURES" | jq -r --arg sig "$SIGNATURE" '
        [.[] | select((.job_name + " / " + .step_name) == $sig)] | .[0].issue_number // empty
    ')
    if [ -z "$THIS_ISSUE" ]; then
        echo "  -> signature '${SIGNATURE}' not found in new_failures, skipping" >&2
        continue
    fi

    echo "  -> #${THIS_ISSUE} (${SIGNATURE}) flagged as likely duplicate of #${MATCHED_ISSUE}" >&2

    MATCHED_TITLE=$(gh issue view "$MATCHED_ISSUE" --repo "$CI_REPO" --json title -q .title 2>/dev/null \
        || echo "issue #${MATCHED_ISSUE}")

    BODY="<!-- rocm-nightly-claude-debug:${SIGNATURE} -->
**Outcome:** Likely duplicate root cause

This looks like the same underlying issue as #${MATCHED_ISSUE} (${MATCHED_TITLE}): ${REASON}

Flagged automatically before a full debug run was dispatched for this
signature - cross-referencing rather than re-deriving the same analysis
here. This is a quick comparison, not independent verification of this
specific failure - if it turns out unrelated on closer inspection, comment
here and treat this issue as unanalyzed again. Not auto-closed - a human
decides whether to actually close this as a duplicate."

    gh issue comment "$THIS_ISSUE" --repo "$CI_REPO" --body "$BODY" >/dev/null \
        || echo "Warning: could not comment on #${THIS_ISSUE}" >&2
    gh issue edit "$THIS_ISSUE" --repo "$CI_REPO" --add-label "$LABEL" >/dev/null 2>&1 \
        || echo "Warning: could not label #${THIS_ISSUE}" >&2
    gh issue edit "$THIS_ISSUE" --repo "$CI_REPO" \
        --title "Likely duplicate of #${MATCHED_ISSUE}: ${MATCHED_TITLE} (${SIGNATURE})" \
        >/dev/null 2>&1 \
        || echo "Warning: could not retitle #${THIS_ISSUE}" >&2
done

# Recompute matched signatures in this (non-subshell) context - the `while`
# loop above ran in a pipeline subshell, so its own variable writes don't
# survive; filtering again here against VALID_MATCHES is cheap and avoids
# needing to thread state back out of that subshell.
MATCHED_SIGNATURES=$(printf '%s' "$VALID_MATCHES" | jq -c '[.[].signature]')

printf '%s' "$NEW_FAILURES" | jq -c --argjson matched "$MATCHED_SIGNATURES" '
    [.[] | select(((.job_name + " / " + .step_name) as $s | $matched | index($s) != null) | not)]
'
