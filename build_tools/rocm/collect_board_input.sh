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
# Reads every open infra-monitor issue (rocm-infra-error, rbe-node-health)
# and writes two things: the input for the prioritize-infra-issues skill (one
# block per issue with the facts a priority depends on - category, current
# priority, age, latest analysis outcome, whether a PR exists, duplicates,
# recurrence in the last few monitored runs), and each issue's board column,
# derived from the labels and comments the monitor pipeline leaves behind.
#
# Usage: collect_board_input.sh <ci_repo> <lookback_runs> \
#          <data_out_file> <issues_out_file>
#
# Args:
#   ci_repo:         "owner/repo" holding the issues and the monitored runs.
#   lookback_runs:   how many recent completed runs of each workflow in
#                    MONITORED_WORKFLOWS to scan for recurrences.
#   data_out_file:   the skill's INPUT_FILE.
#   issues_out_file: JSON array of {number, priority, status} for every
#                    open issue: priority is the current priority:Px label
#                    or "", status the board column. sync_issue_board.sh
#                    touches only these issues.
#
# Env:
#   MONITORED_WORKFLOWS: space-separated workflow file names to scan.
#
# Exit codes:
#   0: Success (including "no open issues")
#   1: Error

set -euo pipefail

if [ $# -ne 4 ]; then
    echo "Usage: $0 <ci_repo> <lookback_runs> <data_out_file> <issues_out_file>" >&2
    exit 1
fi

CI_REPO="$1"
LOOKBACK_RUNS="$2"
DATA_OUT="$3"
ISSUES_OUT="$4"
MONITORED_WORKFLOWS="${MONITORED_WORKFLOWS:-rocm_xla_ci_nightly.yml rocm_xla_ci_sanitizers.yml}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NOW=$(date -u +%s)

: > "$DATA_OUT"

ISSUES=$(
    for LABEL in rocm-infra-error rbe-node-health; do
        gh issue list --repo "$CI_REPO" --label "$LABEL" --state open --limit 200 \
            --json number,title,body,labels,createdAt,updatedAt
    done | jq -s -c 'add | unique_by(.number) | sort_by(.number)'
)
ISSUE_COUNT=$(printf '%s' "$ISSUES" | jq 'length')
echo '[]' > "$ISSUES_OUT"
if [ "$ISSUE_COUNT" -eq 0 ]; then
    echo "No open infra issues - nothing to sync." >&2
    exit 0
fi
echo "Collecting ${ISSUE_COUNT} open issue(s)." >&2

# Signature -> run dates it failed in, over the last LOOKBACK_RUNS completed
# runs of each monitored workflow. Every failure counts here, including
# ignored steps: only signatures that already have an issue are looked up.
SEEN_FILE=$(mktemp)
ISSUE_LINES=$(mktemp)
trap 'rm -f "$SEEN_FILE" "$ISSUE_LINES"' EXIT
OLDEST_RUN=""
TOTAL_RUNS=0
for WORKFLOW in $MONITORED_WORKFLOWS; do
    RUNS=$(gh run list --repo "$CI_REPO" --workflow "$WORKFLOW" --status completed \
        --limit "$LOOKBACK_RUNS" --json databaseId,createdAt) || continue
    while IFS=$'\t' read -r RUN_ID CREATED; do
        [ -z "$RUN_ID" ] && continue
        TOTAL_RUNS=$((TOTAL_RUNS + 1))
        DAY="${CREATED%%T*}"
        if [ -z "$OLDEST_RUN" ] || [[ "$DAY" < "$OLDEST_RUN" ]]; then OLDEST_RUN="$DAY"; fi
        IGNORED_STEP_MARKER="" MONITORED_JOB_PATTERN="" \
            "${SCRIPT_DIR}/collect_run_failures.sh" "$CI_REPO" "$RUN_ID" 2>/dev/null \
            | jq -r --arg d "$DAY" '"\(.job_name) / \(.step_name)\t\($d)"' >> "$SEEN_FILE" || true
    done < <(printf '%s' "$RUNS" | jq -r '.[] | "\(.databaseId)\t\(.createdAt)"')
done

{
    echo "=== Open infra issues to prioritize ==="
    echo "Recurrence window: last ${LOOKBACK_RUNS} completed runs of each of:"
    echo "  ${MONITORED_WORKFLOWS} (${TOTAL_RUNS} runs, since ${OLDEST_RUN:-n/a})"
    echo
} >> "$DATA_OUT"

printf '%s' "$ISSUES" | jq -c '.[]' | while IFS= read -r ISSUE; do
    NUMBER=$(printf '%s' "$ISSUE" | jq -r '.number')
    TITLE=$(printf '%s' "$ISSUE" | jq -r '.title')
    LABELS=$(printf '%s' "$ISSUE" | jq -r '[.labels[].name] | join(", ")')
    PRIORITY=$(printf '%s' "$ISSUE" | jq -r \
        '[.labels[].name | select(test("^priority:P[0-3]$")) | ltrimstr("priority:")] | .[0] // ""')
    CREATED=$(printf '%s' "$ISSUE" | jq -r '.createdAt')
    UPDATED=$(printf '%s' "$ISSUE" | jq -r '.updatedAt')
    AGE_DAYS=$(( (NOW - $(date -u -d "$CREATED" +%s)) / 86400 ))
    SIGNATURE=$(printf '%s' "$ISSUE" | jq -r '.body' \
        | grep -oE '<!-- rocm-nightly-failure:.* -->' | head -n1 \
        | sed -E 's/^<!-- rocm-nightly-failure:(.*) -->$/\1/' || true)

    COMMENTS=$(gh api --paginate "/repos/${CI_REPO}/issues/${NUMBER}/comments" 2>/dev/null \
        | jq -s -c 'add // []' || echo '[]')
    OUTCOME=$(printf '%s' "$COMMENTS" \
        | jq -r '[.[].body | select(contains("**Outcome:**"))] | last // ""' \
        | grep -m1 -oE '\*\*Outcome:\*\* .*' | sed 's/\*\*Outcome:\*\* //' || true)
    HAS_PR=$(printf '%s' "$COMMENTS" | jq -r 'any(.[]; .body | contains("[draft PR]("))')
    HUMAN_COMMENTS=$(printf '%s' "$COMMENTS" | jq -r '[.[] | select(.user.type != "Bot")] | length')
    has_label() { printf '%s' "$ISSUE" | jq -e --arg l "$1" 'any(.labels[]; .name == $l)' >/dev/null; }
    if has_label rocm-infra-duplicate-root-cause; then
        STATUS="Duplicate"
    elif [ "$HAS_PR" = "true" ]; then
        STATUS="PR open"
    else
        case "$OUTCOME" in
            "Already fixed upstream") STATUS="Done" ;;
            "Fix found"|"Possible fix (unverified)") STATUS="Fix proposed" ;;
            "") if printf '%s' "$LABELS" | grep -q 'nightly-[a-z]*-failure'; then
                    STATUS="Analyzing"
                else
                    STATUS="Triage"
                fi ;;
            *) STATUS="Needs human" ;;
        esac
    fi
    jq -cn --argjson n "$NUMBER" --arg p "$PRIORITY" --arg s "$STATUS" \
        '{number: $n, priority: $p, status: $s}' >> "$ISSUE_LINES"

    DUPLICATES=$(printf '%s' "$ISSUES" | jq -r --arg p "Likely duplicate of #${NUMBER}:" \
        '[.[] | select(.title | startswith($p)) | "#\(.number)"] | join(", ")')

    if [ -n "$SIGNATURE" ]; then
        SEEN_DAYS=$(awk -F'\t' -v s="$SIGNATURE" '$1 == s { print $2 }' "$SEEN_FILE" | sort -u)
        SEEN_COUNT=$(printf '%s' "$SEEN_DAYS" | grep -c . || true)
        LAST_SEEN=$(printf '%s\n' "$SEEN_DAYS" | tail -n1)
        RECURRENCE="failed on ${SEEN_COUNT} distinct day(s) in the window${LAST_SEEN:+, last on ${LAST_SEEN}}"
    else
        RECURRENCE="n/a (not a nightly-failure signature)"
    fi

    {
        echo "--- Issue #${NUMBER} ---"
        echo "Title: ${TITLE}"
        echo "Labels: ${LABELS}"
        echo "Board column: ${STATUS}"
        echo "Signature: ${SIGNATURE:-n/a}"
        echo "Age: ${AGE_DAYS} days (opened ${CREATED%%T*}, last activity ${UPDATED%%T*})"
        echo "Recurrence: ${RECURRENCE}"
        echo "Latest analysis outcome: ${OUTCOME:-none yet}"
        echo "Draft PR opened: ${HAS_PR}"
        echo "Human comments: ${HUMAN_COMMENTS}"
        echo "Open duplicates pointing here: ${DUPLICATES:-none}"
        echo
    } >> "$DATA_OUT"
done

jq -s -c '.' "$ISSUE_LINES" > "$ISSUES_OUT"
