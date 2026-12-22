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
# Applies the handle-priority-request skill's (untrusted) answer to one
# `@claude priority ...` request: sets the priority:Px label, pins or unpins
# it, and replies on the issue. Always replies, so the same request is never
# attempted twice.
#
# Usage: apply_priority_request.sh <issue_number> <commenter_login> \
#          <instructions_hash> <result_json_file> <ci_repo>
#
# Args:
#   issue_number:      the issue the request was posted on.
#   commenter_login:   who asked, for the reply.
#   instructions_hash: from collect_claude_mention_targets.sh; goes into the
#                      `<!-- claude-priority-mention:HASH -->` dedup marker.
#   result_json_file:  the skill's answer, a JSON object
#                      {issue_number, priority, pin, reply}.
#   ci_repo:           "owner/repo" holding the issue.
#
# The reply carries `<!-- rocm-infra-priority-pin:Px -->` when pinning and
# `<!-- rocm-infra-priority-pin:none -->` when unpinning; the latest one on
# an issue decides whether the scheduled re-rank may change its priority
# (collect_prioritize_input.sh).
#
# Exit codes:
#   0: Replied (whatever the answer was)
#   1: Usage error, or the reply could not be posted

set -uo pipefail

if [ $# -ne 5 ]; then
    echo "Usage: $0 <issue_number> <commenter_login> <instructions_hash> <result_json_file> <ci_repo>" >&2
    exit 1
fi

ISSUE_NUMBER="$1"
COMMENTER_LOGIN="$2"
INSTRUCTIONS_HASH="$3"
RESULT_FILE="$4"
CI_REPO="$5"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MENTION_MARKER="<!-- claude-priority-mention:${INSTRUCTIONS_HASH} -->"

RESULT=$(cat "$RESULT_FILE" 2>/dev/null || true)
if ! printf '%s' "$RESULT" | jq -e --arg n "$ISSUE_NUMBER" \
        'type == "object" and (.issue_number | tostring) == $n' >/dev/null 2>&1; then
    echo "Warning: no valid answer for #${ISSUE_NUMBER}:" >&2
    printf '%s\n' "$RESULT" >&2
    RESULT='{"priority": null, "pin": false, "reply": "Could not work out a priority from this request - nothing was changed. Try e.g. `@claude priority P1` or `@claude prioritize this higher`."}'
fi

PRIORITY=$(printf '%s' "$RESULT" | jq -r '.priority // empty')
PIN=$(printf '%s' "$RESULT" | jq -r 'if .pin == true then "true" else "false" end')
REPLY=$(printf '%s' "$RESULT" | jq -r '.reply // ""' | cut -c1-1000)
case "$PRIORITY" in
    P0|P1|P2|P3) ;;
    *) PRIORITY="" ;;
esac

if [ -z "$PRIORITY" ]; then
    BODY="${MENTION_MARKER}
@${COMMENTER_LOGIN} ${REPLY:-Nothing was changed.}"
else
    PREVIOUS=$(gh issue view "$ISSUE_NUMBER" --repo "$CI_REPO" --json labels \
        -q '[.labels[].name | select(test("^priority:P[0-3]$")) | ltrimstr("priority:")] | .[0] // ""' \
        2>/dev/null || true)
    if ! "${SCRIPT_DIR}/set_issue_priority.sh" "$CI_REPO" "$ISSUE_NUMBER" "$PRIORITY"; then
        BODY="${MENTION_MARKER}
@${COMMENTER_LOGIN} Could not set the priority:${PRIORITY} label - nothing was changed. See the workflow run log."
    else
        if [ "$PIN" = "true" ]; then
            PIN_MARKER="<!-- rocm-infra-priority-pin:${PRIORITY} -->"
            PIN_NOTE="Pinned: the daily re-rank keeps it. \`@claude priority auto\` hands it back to automatic ranking."
        else
            PIN_MARKER="<!-- rocm-infra-priority-pin:none -->"
            PIN_NOTE="Not pinned: the daily re-rank may change it."
        fi
        BODY="${MENTION_MARKER}
${PIN_MARKER}
**Priority:** ${PREVIOUS:-none} -> **${PRIORITY}** (requested by @${COMMENTER_LOGIN}). ${REPLY}

${PIN_NOTE}"
    fi
fi

gh issue comment "$ISSUE_NUMBER" --repo "$CI_REPO" --body "$BODY" >/dev/null || {
    echo "Error: could not reply on #${ISSUE_NUMBER}" >&2
    exit 1
}
echo "Replied on #${ISSUE_NUMBER}${PRIORITY:+: ${PREVIOUS:-none} -> ${PRIORITY}, pinned=${PIN}}" >&2
