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
# Applies the prioritize-infra-issues skill's (untrusted) output: on every
# issue whose priority changed, sets the priority:Px label (removing any
# other) and comments the reason.
#
# Usage: apply_priorities.sh <issues_json_file> <results_json_file> <ci_repo>
#
# Args:
#   issues_json_file:  {number, priority} array from
#                      collect_prioritize_input.sh; only these issues are
#                      touched.
#   results_json_file: the skill's answer, a JSON array of
#                      {issue_number, priority, reason}. Entries for other
#                      issues or with a priority outside P0..P3 are dropped.
#   ci_repo:           "owner/repo" holding the issues.
#
# Exit codes:
#   0: Success (including "nothing valid to apply")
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
if ! printf '%s' "$RAW_RESULTS" | jq -e 'type == "array"' >/dev/null 2>&1; then
    echo "Warning: prioritize output was not a JSON array, nothing applied:" >&2
    printf '%s\n' "$RAW_RESULTS" >&2
    exit 0
fi

# Only changed priorities; the last valid answer wins if the model repeats
# an issue.
CHANGES=$(printf '%s' "$RAW_RESULTS" | jq -c --argjson issues "$ISSUES" '
    ($issues | map({key: (.number | tostring), value: .priority}) | from_entries) as $current
    | [.[] | select(type == "object")
        | .issue_number |= tostring
        | select($current[.issue_number] != null)
        | select(.priority | IN("P0", "P1", "P2", "P3"))
        | . + {previous: $current[.issue_number]}]
    | group_by(.issue_number) | map(last)
    | map(select(.priority != .previous))
')
echo "$(printf '%s' "$CHANGES" | jq 'length') of $(printf '%s' "$ISSUES" | jq 'length') issue priorities changed." >&2

priority_color() {
    case "$1" in
        P0) echo "b60205" ;;
        P1) echo "d93f0b" ;;
        P2) echo "fbca04" ;;
        P3) echo "c5def5" ;;
    esac
}
priority_description() {
    case "$1" in
        P0) echo "Infra monitor priority: blocks the nightly, fix now" ;;
        P1) echo "Infra monitor priority: real regression, fix this week" ;;
        P2) echo "Infra monitor priority: important, not urgent" ;;
        P3) echo "Infra monitor priority: low impact or one-off" ;;
    esac
}
for P in P0 P1 P2 P3; do
    "${SCRIPT_DIR}/ensure_issue_label.sh" "$CI_REPO" "priority:${P}" \
        "$(priority_color "$P")" "$(priority_description "$P")"
done

printf '%s' "$CHANGES" | jq -c '.[]' | while IFS= read -r ENTRY; do
    NUMBER=$(printf '%s' "$ENTRY" | jq -r '.issue_number')
    PRIORITY=$(printf '%s' "$ENTRY" | jq -r '.priority')
    PREVIOUS=$(printf '%s' "$ENTRY" | jq -r '.previous')
    REASON=$(printf '%s' "$ENTRY" | jq -r '.reason // ""' | head -n1 | cut -c1-500)

    echo "  #${NUMBER}: ${PREVIOUS:-none} -> ${PRIORITY}" >&2
    EDIT_ARGS=(--add-label "priority:${PRIORITY}")
    [ -n "$PREVIOUS" ] && EDIT_ARGS+=(--remove-label "priority:${PREVIOUS}")
    gh issue edit "$NUMBER" --repo "$CI_REPO" "${EDIT_ARGS[@]}" >/dev/null 2>&1 \
        || { echo "Warning: could not relabel #${NUMBER}" >&2; continue; }
    gh issue comment "$NUMBER" --repo "$CI_REPO" \
        --body "**Priority:** ${PREVIOUS:-none} -> **${PRIORITY}**. ${REASON}" >/dev/null \
        || echo "Warning: could not comment on #${NUMBER}" >&2
done
