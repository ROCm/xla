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
# Prepares the input for a root-cause-duplicate check: pure comparison data
# (no instructions - those live in the check-root-cause-duplicate skill)
# pitting each of this run's newly-queued failures against every other
# open, already-analyzed rocm-infra-error issue, plus a reference file the
# caller uses afterward to validate whatever Claude answers against real
# data (never trust a model-produced issue number/signature blindly).
#
# This is a *second* filter, layered on top of (never instead of) the
# existing job/step-signature dedup in collect_claude_debug_targets.sh - it
# only ever sees failures that already survived that check as genuinely new
# signatures.
#
# Usage: collect_duplicate_candidates.sh <new_failures_json_file> <ci_repo> \
#          <data_out_file> <valid_refs_out_file>
#
# Args:
#   new_failures_json_file: path to a JSON file holding the array produced
#     by collect_claude_debug_targets.sh (each element has at least
#     issue_number, job_id, job_name, step_name).
#   ci_repo: repository hosting the issues and job logs, "owner/repo".
#   data_out_file: where to write the comparison data - this is the exact
#     file the check-root-cause-duplicate skill reads as its own INPUT_FILE
#     argument.
#   valid_refs_out_file: where to write {"signatures": [...], "issue_numbers": [...]}
#     - the only signatures/issue numbers the caller should ever act on,
#     whatever Claude's output claims.
#
# Output: nothing on stdout; writes the two files above. Writes
#   '{"signatures":[],"issue_numbers":[]}' to valid_refs_out_file and an
#   empty data file if there is nothing to compare (no new failures, or no
#   candidate issues) - the caller should treat that as "skip the Claude
#   step entirely".
#
# Exit codes:
#   0: Success (including "nothing to compare")
#   1: Error

set -euo pipefail

if [ $# -ne 4 ]; then
    echo "Usage: $0 <new_failures_json_file> <ci_repo> <data_out_file> <valid_refs_out_file>" >&2
    exit 1
fi

NEW_FAILURES_FILE="$1"
CI_REPO="$2"
DATA_OUT="$3"
VALID_REFS_OUT="$4"

LABEL="rocm-infra-error"
# How much of a failing job's log to show the model - enough to carry the
# actual error, not the full (often huge) bazel/test output.
LOG_EXCERPT_LINES=150
# How much of a candidate issue's own root-cause comment to quote - its
# final report, not the whole thread.
ROOT_CAUSE_EXCERPT_CHARS=1500

: > "$DATA_OUT"
echo '{"signatures":[],"issue_numbers":[]}' > "$VALID_REFS_OUT"

NEW_FAILURES=$(cat "$NEW_FAILURES_FILE")
NEW_FAILURE_COUNT=$(printf '%s' "$NEW_FAILURES" | jq 'length')
if [ "$NEW_FAILURE_COUNT" -eq 0 ]; then
    echo "No new failures to check - nothing to do." >&2
    exit 0
fi

# Candidates: every OPEN rocm-infra-error issue that (a) isn't one of this
# run's own new-failure issues and (b) has already been analyzed -
# analyze-and-propose-fix's Step 5b only computes a new title away from the
# generic "Nightly CI Failure: ..." placeholder once it actually has a root
# cause (post_analysis_report does the actual rewrite), so an unrewritten
# title cheaply means "nothing to compare against yet", with no extra API
# call needed to find out.
OWN_ISSUE_NUMBERS=$(printf '%s' "$NEW_FAILURES" | jq -c '[.[].issue_number | tonumber]')

ALL_OPEN=$(gh issue list --repo "$CI_REPO" --state open --label "$LABEL" --limit 1000 \
    --json number,title)

CANDIDATES=$(printf '%s' "$ALL_OPEN" | jq -c --argjson own "$OWN_ISSUE_NUMBERS" '
    [.[] | select(([.number] | inside($own)) | not)
         | select(.title | startswith("Nightly CI Failure: ") | not)]
')
CANDIDATE_COUNT=$(printf '%s' "$CANDIDATES" | jq 'length')

if [ "$CANDIDATE_COUNT" -eq 0 ]; then
    echo "No already-analyzed open issues to compare against - nothing to do." >&2
    exit 0
fi

echo "Comparing ${NEW_FAILURE_COUNT} new failure(s) against ${CANDIDATE_COUNT} candidate issue(s)." >&2

# Root-cause excerpt for a candidate issue: its own final-report comment -
# the one with a "**Outcome:**" line (analyze-and-propose-fix's Step 5
# always includes one, posted by post_analysis_report). Empty if somehow
# missing (label added by hand, mid-flight analysis, etc.) - such a
# candidate is still listed, just with nothing to compare, so the model can
# discount it on its own.
root_cause_excerpt() {
    local ISSUE_NUMBER="$1"
    gh api --paginate "/repos/${CI_REPO}/issues/${ISSUE_NUMBER}/comments" \
        | jq -r '[.[] | select(.body | contains("**Outcome:**"))] | last | .body // empty' \
        | cut -c "1-${ROOT_CAUSE_EXCERPT_CHARS}"
}

# Short, tail-biased excerpt of a failing job's own log - just enough to
# carry the actual error, not the full (often huge) build/test output.
log_excerpt() {
    local JOB_ID="$1"
    gh api --allow-escape-sequences "/repos/${CI_REPO}/actions/jobs/${JOB_ID}/logs" \
        | tr -d '\r' \
        | tail -n "$LOG_EXCERPT_LINES"
}

# Pure data only below - the comparison methodology and output format are
# the check-root-cause-duplicate skill's job to know, not this file's; the
# skill reads this exact file as its own INPUT_FILE argument.
{
    echo "=== New failures ==="
    echo
} >> "$DATA_OUT"

printf '%s' "$NEW_FAILURES" | jq -c '.[]' | while IFS= read -r FAILURE; do
    JOB_ID=$(printf '%s' "$FAILURE" | jq -r '.job_id')
    JOB_NAME=$(printf '%s' "$FAILURE" | jq -r '.job_name')
    STEP_NAME=$(printf '%s' "$FAILURE" | jq -r '.step_name')
    SIGNATURE="${JOB_NAME} / ${STEP_NAME}"

    {
        echo "--- Signature: ${SIGNATURE} ---"
        echo "Log excerpt (last ${LOG_EXCERPT_LINES} lines):"
        echo '```'
        log_excerpt "$JOB_ID" || echo "(log unavailable)"
        echo '```'
        echo
    } >> "$DATA_OUT"
done

{
    echo "=== Candidate existing issues (already analyzed) ==="
    echo
} >> "$DATA_OUT"

printf '%s' "$CANDIDATES" | jq -c '.[]' | while IFS= read -r CANDIDATE; do
    NUMBER=$(printf '%s' "$CANDIDATE" | jq -r '.number')
    TITLE=$(printf '%s' "$CANDIDATE" | jq -r '.title')

    {
        echo "--- Issue #${NUMBER}: ${TITLE} ---"
        echo "Root cause (from its final report):"
        root_cause_excerpt "$NUMBER" || echo "(no report found)"
        echo
    } >> "$DATA_OUT"
done

# What the caller is allowed to trust from Claude's answer - anything else
# (a hallucinated issue number, a mangled signature) must be discarded.
VALID_SIGNATURES=$(printf '%s' "$NEW_FAILURES" | jq -c '[.[] | (.job_name + " / " + .step_name)]')
VALID_ISSUE_NUMBERS=$(printf '%s' "$CANDIDATES" | jq -c '[.[].number]')
jq -nc --argjson sigs "$VALID_SIGNATURES" --argjson nums "$VALID_ISSUE_NUMBERS" \
    '{signatures: $sigs, issue_numbers: $nums}' > "$VALID_REFS_OUT"
