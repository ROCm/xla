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
# Set an infra issue's priority label and its card on the infra kanban board
# (a GitHub Projects v2 project), adding the card if it is missing.
#
# Usage: update_issue_board.sh <repository> <issue_number> \
#          [--status <status>] [--priority <P0|P1|P2|P3>]
#
# Args:
#   repository:   "owner/repo" holding the issue.
#   issue_number: the issue to update.
#   --status:     the column the issue's state maps to: an option of the
#                 board's "Status" field. Applied only when it differs from
#                 the one this script last applied (kept in the "Auto status"
#                 text field), so a card a human moved stays where it is
#                 until the issue itself moves on.
#   --priority:   P0 (most urgent) .. P3. Sets the matching "priority:Px"
#                 label (removing any other) and the board's "Priority".
#
# Env:
#   GH_TOKEN:       repo token, used for labels.
#   PROJECT_TOKEN:  token that can write the project (GITHUB_TOKEN cannot
#                   write org projects). Empty: only the label is set.
#   PROJECT_OWNER:  org or user owning the project. Default: ROCm.
#   PROJECT_NUMBER: the project's number. Empty: only the label is set.
#
# Exit codes:
#   0: Always, once the arguments parse - problems are warnings on stderr,
#      so one bad issue never stops the sync of the others.
#   1: Usage error.

set -uo pipefail

usage() {
    echo "Usage: $0 <repository> <issue_number> [--status <status>] [--priority <P0|P1|P2|P3>]" >&2
    exit 1
}

[ $# -ge 2 ] || usage
REPOSITORY="$1"
ISSUE_NUMBER="$2"
shift 2

STATUS=""
PRIORITY=""
while [ $# -gt 0 ]; do
    case "$1" in
        --status) [ $# -ge 2 ] || usage; STATUS="$2"; shift 2 ;;
        --priority) [ $# -ge 2 ] || usage; PRIORITY="$2"; shift 2 ;;
        *) usage ;;
    esac
done

case "$PRIORITY" in
    ""|P0|P1|P2|P3) ;;
    *) echo "Invalid priority '${PRIORITY}', expected P0..P3" >&2; exit 1 ;;
esac

PROJECT_OWNER="${PROJECT_OWNER:-ROCm}"
PROJECT_NUMBER="${PROJECT_NUMBER:-}"
PROJECT_TOKEN="${PROJECT_TOKEN:-}"
AUTO_STATUS_FIELD="Auto status"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

warn() { echo "Warning: $*" >&2; }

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

if [ -n "$PRIORITY" ]; then
    CURRENT_LABELS=$(gh issue view "$ISSUE_NUMBER" --repo "$REPOSITORY" --json labels \
        -q '.labels[].name' 2>/dev/null || true)
    EDIT_ARGS=()
    grep -qx "priority:${PRIORITY}" <<< "$CURRENT_LABELS" || EDIT_ARGS+=(--add-label "priority:${PRIORITY}")
    while IFS= read -r LABEL; do
        case "$LABEL" in
            "priority:${PRIORITY}") ;;
            priority:P[0-9]) EDIT_ARGS+=(--remove-label "$LABEL") ;;
        esac
    done <<< "$CURRENT_LABELS"
    if [ ${#EDIT_ARGS[@]} -gt 0 ]; then
        "${SCRIPT_DIR}/ensure_issue_label.sh" "$REPOSITORY" "priority:${PRIORITY}" \
            "$(priority_color "$PRIORITY")" "$(priority_description "$PRIORITY")"
        gh issue edit "$ISSUE_NUMBER" --repo "$REPOSITORY" "${EDIT_ARGS[@]}" >/dev/null 2>&1 \
            || warn "could not set label priority:${PRIORITY} on #${ISSUE_NUMBER}"
    fi
fi

if [ -z "$PROJECT_NUMBER" ] || [ -z "$PROJECT_TOKEN" ]; then
    echo "Board not configured (PROJECT_NUMBER/PROJECT_TOKEN unset), skipping card for #${ISSUE_NUMBER}" >&2
    exit 0
fi

graphql() { GH_TOKEN="$PROJECT_TOKEN" gh api graphql "$@"; }

# Cached per run by the caller through PROJECT_JSON_CACHE, to avoid one
# project-schema query per issue.
PROJECT_JSON_CACHE="${PROJECT_JSON_CACHE:-}"
if [ -n "$PROJECT_JSON_CACHE" ] && [ -s "$PROJECT_JSON_CACHE" ]; then
    PROJECT_JSON=$(cat "$PROJECT_JSON_CACHE")
else
    # repositoryOwner + ProjectV2Owner resolves both org- and user-owned
    # projects with one query.
    PROJECT_JSON=$(graphql -f owner="$PROJECT_OWNER" -F number="$PROJECT_NUMBER" -f query='
      query($owner: String!, $number: Int!) {
        repositoryOwner(login: $owner) {
          ... on ProjectV2Owner {
            projectV2(number: $number) {
              id
              fields(first: 50) {
                nodes {
                  ... on ProjectV2Field { id name dataType }
                  ... on ProjectV2SingleSelectField { id name options { id name } }
                }
              }
            }
          }
        }
      }' --jq '.data.repositoryOwner.projectV2') || { warn "could not read project ${PROJECT_OWNER}#${PROJECT_NUMBER}"; exit 0; }
    [ -n "$PROJECT_JSON_CACHE" ] && printf '%s' "$PROJECT_JSON" > "$PROJECT_JSON_CACHE"
fi
PROJECT_ID=$(printf '%s' "$PROJECT_JSON" | jq -r '.id // empty')
[ -n "$PROJECT_ID" ] || { warn "project ${PROJECT_OWNER}#${PROJECT_NUMBER} not found or not visible to PROJECT_TOKEN"; exit 0; }

field_id() {
    printf '%s' "$PROJECT_JSON" | jq -r --arg f "$1" '.fields.nodes[] | select(.name == $f) | .id' | head -n1
}

ISSUE_NODE_ID=$(gh api "/repos/${REPOSITORY}/issues/${ISSUE_NUMBER}" --jq '.node_id' 2>/dev/null) \
    || { warn "could not resolve issue #${ISSUE_NUMBER}"; exit 0; }

# Returns the existing item if the issue is already on the board.
ITEM_ID=$(graphql -f project="$PROJECT_ID" -f content="$ISSUE_NODE_ID" -f query='
  mutation($project: ID!, $content: ID!) {
    addProjectV2ItemById(input: {projectId: $project, contentId: $content}) { item { id } }
  }' --jq '.data.addProjectV2ItemById.item.id') \
    || { warn "could not add #${ISSUE_NUMBER} to the board"; exit 0; }

ITEM_VALUES=$(graphql -f item="$ITEM_ID" -f query='
  query($item: ID!) {
    node(id: $item) {
      ... on ProjectV2Item {
        fieldValues(first: 50) {
          nodes {
            ... on ProjectV2ItemFieldSingleSelectValue { name field { ... on ProjectV2FieldCommon { name } } }
            ... on ProjectV2ItemFieldTextValue { text field { ... on ProjectV2FieldCommon { name } } }
          }
        }
      }
    }
  }' --jq '[.data.node.fieldValues.nodes[] | select(.field.name != null) | {key: .field.name, value: (.name // .text)}] | from_entries' \
    2>/dev/null || echo '{}')
current_value() { printf '%s' "$ITEM_VALUES" | jq -r --arg f "$1" '.[$f] // ""'; }

set_single_select() {
    local FIELD="$1" VALUE="$2" FIELD_ID OPTION_ID
    [ "$(current_value "$FIELD")" = "$VALUE" ] && return 0
    FIELD_ID=$(field_id "$FIELD")
    OPTION_ID=$(printf '%s' "$PROJECT_JSON" | jq -r --arg f "$FIELD" --arg v "$VALUE" \
        '.fields.nodes[] | select(.name == $f) | .options[]? | select(.name == $v) | .id' | head -n1)
    if [ -z "$FIELD_ID" ] || [ -z "$OPTION_ID" ]; then
        warn "board has no single-select field '${FIELD}' with option '${VALUE}'"
        return 1
    fi
    graphql -f project="$PROJECT_ID" -f item="$ITEM_ID" -f field="$FIELD_ID" -f option="$OPTION_ID" -f query='
      mutation($project: ID!, $item: ID!, $field: ID!, $option: String!) {
        updateProjectV2ItemFieldValue(input: {
          projectId: $project, itemId: $item, fieldId: $field,
          value: {singleSelectOptionId: $option}
        }) { projectV2Item { id } }
      }' >/dev/null \
        || { warn "could not set ${FIELD}=${VALUE} on #${ISSUE_NUMBER}"; return 1; }
}

set_text() {
    local FIELD="$1" VALUE="$2" FIELD_ID
    FIELD_ID=$(field_id "$FIELD")
    [ -n "$FIELD_ID" ] || { warn "board has no text field '${FIELD}'"; return 1; }
    graphql -f project="$PROJECT_ID" -f item="$ITEM_ID" -f field="$FIELD_ID" -f text="$VALUE" -f query='
      mutation($project: ID!, $item: ID!, $field: ID!, $text: String!) {
        updateProjectV2ItemFieldValue(input: {
          projectId: $project, itemId: $item, fieldId: $field, value: {text: $text}
        }) { projectV2Item { id } }
      }' >/dev/null \
        || { warn "could not set ${FIELD} on #${ISSUE_NUMBER}"; return 1; }
}

if [ -n "$STATUS" ]; then
    LAST_AUTO=$(current_value "$AUTO_STATUS_FIELD")
    CURRENT_STATUS=$(current_value "Status")
    # Without an "Auto status" field there is no way to tell a manual move
    # apart, so the card always follows the issue's state.
    if [ -z "$(field_id "$AUTO_STATUS_FIELD")" ] || [ -z "$CURRENT_STATUS" ] || [ "$STATUS" != "$LAST_AUTO" ]; then
        set_single_select "Status" "$STATUS" && [ -n "$(field_id "$AUTO_STATUS_FIELD")" ] \
            && [ "$STATUS" != "$LAST_AUTO" ] && set_text "$AUTO_STATUS_FIELD" "$STATUS"
    fi
fi
[ -n "$PRIORITY" ] && set_single_select "Priority" "$PRIORITY"

echo "Board synced for #${ISSUE_NUMBER}${STATUS:+ status=${STATUS}}${PRIORITY:+ priority=${PRIORITY}}" >&2
exit 0
