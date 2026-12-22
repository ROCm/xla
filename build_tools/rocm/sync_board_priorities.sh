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
# Mirror infra issues' priority:Px labels onto the infra board (a GitHub
# Projects v2 project): each issue gets a card, and the card's "Priority"
# single-select field is set to the label's level (cleared if the issue has
# no priority label). Boards can't sort or group by labels, only by fields,
# so the label stays the source of truth and this only copies it.
#
# Usage: sync_board_priorities.sh <ci_repo> [issue_number ...]
#
# Args:
#   ci_repo:      "owner/repo" holding the issues.
#   issue_number: issues to sync. Default: every open issue labeled
#                 rocm-infra-error or rbe-node-health.
#
# Env:
#   GH_TOKEN:       repo token, to read the issues.
#   PROJECT_TOKEN:  token with org Projects read/write, e.g. a GitHub App
#                   installation token (GITHUB_TOKEN cannot write org
#                   projects). Empty: nothing is synced.
#   PROJECT_OWNER:  org owning the project. Default: ROCm.
#   PROJECT_NUMBER: the project's number. Empty: nothing is synced.
#
# Exit codes:
#   0: Always, once the arguments parse - a board problem is a warning and
#      never fails the step; the labels are already set.
#   1: Usage error.

set -uo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <ci_repo> [issue_number ...]" >&2
    exit 1
fi
CI_REPO="$1"
shift

PROJECT_OWNER="${PROJECT_OWNER:-ROCm}"
PROJECT_NUMBER="${PROJECT_NUMBER:-}"
PROJECT_TOKEN="${PROJECT_TOKEN:-}"

warn() { echo "Warning: $*" >&2; }

if [ -z "$PROJECT_NUMBER" ]; then
    echo "No board configured (PROJECT_NUMBER is empty), nothing to sync." >&2
    exit 0
fi
if [ -z "$PROJECT_TOKEN" ]; then
    # A workflow command, so that the run page shows it as an annotation.
    echo "::warning title=Infra board not updated::No token for project ${PROJECT_OWNER}#${PROJECT_NUMBER}, so priorities were not copied to it. The priority labels are not affected. If the token step failed with \"permissions requested are not granted to this installation\", the repo-management GitHub App lacks the organization permission \"Projects: Read and write\"." >&2
    exit 0
fi

graphql() { GH_TOKEN="$PROJECT_TOKEN" gh api graphql "$@"; }

PROJECT_JSON=$(graphql -f owner="$PROJECT_OWNER" -F number="$PROJECT_NUMBER" -f query='
  query($owner: String!, $number: Int!) {
    organization(login: $owner) {
      projectV2(number: $number) {
        id
        field(name: "Priority") {
          ... on ProjectV2SingleSelectField { id options { id name } }
        }
      }
    }
  }' --jq '.data.organization.projectV2') \
    || { warn "could not read project ${PROJECT_OWNER}#${PROJECT_NUMBER} - check PROJECT_TOKEN's access"; exit 0; }
PROJECT_ID=$(printf '%s' "$PROJECT_JSON" | jq -r '.id // empty')
FIELD_ID=$(printf '%s' "$PROJECT_JSON" | jq -r '.field.id // empty')
if [ -z "$PROJECT_ID" ]; then
    warn "project ${PROJECT_OWNER}#${PROJECT_NUMBER} not found or not visible to PROJECT_TOKEN"
    exit 0
fi
if [ -z "$FIELD_ID" ]; then
    warn "project ${PROJECT_OWNER}#${PROJECT_NUMBER} has no single-select field named \"Priority\""
    exit 0
fi

if [ $# -gt 0 ]; then
    ISSUES=("$@")
else
    mapfile -t ISSUES < <(
        for LABEL in rocm-infra-error rbe-node-health; do
            gh issue list --repo "$CI_REPO" --label "$LABEL" --state open --limit 200 \
                --json number --jq '.[].number'
        done | sort -un)
fi
echo "Syncing ${#ISSUES[@]} issue(s) to ${PROJECT_OWNER}#${PROJECT_NUMBER}." >&2

for NUMBER in "${ISSUES[@]}"; do
    ISSUE_JSON=$(gh issue view "$NUMBER" --repo "$CI_REPO" --json id,labels 2>/dev/null) \
        || { warn "could not read #${NUMBER}"; continue; }
    NODE_ID=$(printf '%s' "$ISSUE_JSON" | jq -r '.id')
    PRIORITY=$(printf '%s' "$ISSUE_JSON" | jq -r \
        '[.labels[].name | select(test("^priority:P[0-3]$")) | ltrimstr("priority:")] | sort | .[0] // ""')

    # Returns the existing card if the issue is already on the board.
    ITEM_ID=$(graphql -f project="$PROJECT_ID" -f content="$NODE_ID" -f query='
      mutation($project: ID!, $content: ID!) {
        addProjectV2ItemById(input: {projectId: $project, contentId: $content}) { item { id } }
      }' --jq '.data.addProjectV2ItemById.item.id') \
        || { warn "could not add #${NUMBER} to the board"; continue; }

    if [ -z "$PRIORITY" ]; then
        graphql -f project="$PROJECT_ID" -f item="$ITEM_ID" -f field="$FIELD_ID" -f query='
          mutation($project: ID!, $item: ID!, $field: ID!) {
            clearProjectV2ItemFieldValue(input: {projectId: $project, itemId: $item, fieldId: $field}) {
              projectV2Item { id }
            }
          }' >/dev/null || warn "could not clear Priority on #${NUMBER}"
        echo "  #${NUMBER}: no priority" >&2
        continue
    fi

    OPTION_ID=$(printf '%s' "$PROJECT_JSON" | jq -r --arg p "$PRIORITY" '.field.options[] | select(.name == $p) | .id')
    if [ -z "$OPTION_ID" ]; then
        warn "the board's Priority field has no option \"${PRIORITY}\""
        continue
    fi
    graphql -f project="$PROJECT_ID" -f item="$ITEM_ID" -f field="$FIELD_ID" -f option="$OPTION_ID" -f query='
      mutation($project: ID!, $item: ID!, $field: ID!, $option: String!) {
        updateProjectV2ItemFieldValue(input: {
          projectId: $project, itemId: $item, fieldId: $field,
          value: {singleSelectOptionId: $option}
        }) { projectV2Item { id } }
      }' >/dev/null && echo "  #${NUMBER}: ${PRIORITY}" >&2 \
        || warn "could not set Priority=${PRIORITY} on #${NUMBER}"
done
