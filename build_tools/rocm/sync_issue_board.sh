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
# Syncs every open infra issue onto the kanban board: its column from
# collect_board_input.sh, and its priority from the prioritize-infra-issues
# skill's (untrusted) answer when there is one, else its current label.
# Comments the reason on every issue whose priority the skill changed.
#
# Usage: sync_issue_board.sh <issues_json_file> <results_json_file> <ci_repo>
#
# Args:
#   issues_json_file:  {number, priority, status} array from
#                      collect_board_input.sh; only these issues are touched.
#   results_json_file: the skill's answer, a JSON array of
#                      {issue_number, priority, reason}; may be missing when
#                      no ranking ran. Entries for other issues or with a
#                      priority outside P0..P3 are dropped.
#   ci_repo:           "owner/repo" holding the issues.
#
# Env: see update_issue_board.sh (GH_TOKEN, PROJECT_*).
#
# Exit codes:
#   0: Success
#   1: Usage error

set -euo pipefail

if [ $# -ne 3 ]; then
    echo "Usage: $0 <issues_json_file> <results_json_file> <ci_repo>" >&2
    exit 1
fi

ISSUES_FILE="$1"
RESULTS_FILE="$2"
CI_REPO="$3"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ISSUES=$(cat "$ISSUES_FILE" 2>/dev/null || echo '[]')
RAW_RESULTS=$(cat "$RESULTS_FILE" 2>/dev/null || true)
if [ -z "$RAW_RESULTS" ]; then
    RAW_RESULTS='[]'
elif ! printf '%s' "$RAW_RESULTS" | jq -e 'type == "array"' >/dev/null 2>&1; then
    echo "Warning: prioritize output was not a JSON array, keeping current priorities:" >&2
    printf '%s\n' "$RAW_RESULTS" >&2
    RAW_RESULTS='[]'
fi

# One entry per issue: the last valid answer wins if the model repeats one.
MERGED=$(printf '%s' "$RAW_RESULTS" | jq -c --argjson issues "$ISSUES" '
    ([.[] | select(type == "object")
        | .issue_number |= tostring
        | select(.priority | IN("P0", "P1", "P2", "P3"))]
     | map({key: .issue_number, value: .}) | from_entries) as $ranked
    | [$issues[] | . as $i | ($ranked[$i.number | tostring]) as $r
        | {number, status, previous: .priority,
           priority: ($r.priority // .priority), reason: ($r.reason // "")}]
')

export PROJECT_JSON_CACHE
PROJECT_JSON_CACHE=$(mktemp)
trap 'rm -f "$PROJECT_JSON_CACHE"' EXIT

echo "Syncing $(printf '%s' "$MERGED" | jq 'length') issue(s) to the board." >&2
printf '%s' "$MERGED" | jq -c '.[]' | while IFS= read -r ENTRY; do
    NUMBER=$(printf '%s' "$ENTRY" | jq -r '.number')
    STATUS=$(printf '%s' "$ENTRY" | jq -r '.status')
    PRIORITY=$(printf '%s' "$ENTRY" | jq -r '.priority')
    PREVIOUS=$(printf '%s' "$ENTRY" | jq -r '.previous')
    REASON=$(printf '%s' "$ENTRY" | jq -r '.reason' | head -n1 | cut -c1-500)

    ARGS=(--status "$STATUS")
    [ -n "$PRIORITY" ] && ARGS+=(--priority "$PRIORITY")
    "${SCRIPT_DIR}/update_issue_board.sh" "$CI_REPO" "$NUMBER" "${ARGS[@]}" >/dev/null

    if [ -n "$PRIORITY" ] && [ "$PRIORITY" != "$PREVIOUS" ]; then
        echo "  #${NUMBER}: ${PREVIOUS:-none} -> ${PRIORITY}" >&2
        gh issue comment "$NUMBER" --repo "$CI_REPO" \
            --body "**Priority:** ${PREVIOUS:-none} -> **${PRIORITY}**. ${REASON}" >/dev/null \
            || echo "Warning: could not comment on #${NUMBER}" >&2
    fi
done
