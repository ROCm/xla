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
# Create a new GitHub issue, label it, and assign it to the standard infra
# team roster (get_infra_issue_team.sh) - the "create" half of the
# find-or-create pattern every automatic infra-tracking issue uses.
#
# Label and each assignee are added separately, after creation, so one
# invalid assignee (lacking repo access) can't make issue creation fail
# atomically and silently drop the label too.
#
# Usage: create_tracked_issue.sh <repository> <label> <title> <body_file>
#
# Output:
#   The new issue number on stdout; diagnostics on stderr.
#
# Exit codes:
#   0: Success
#   1: Error (issue creation itself failed; a labeling/assignment failure
#      afterward is only ever a warning)

set -uo pipefail

if [ $# -ne 4 ]; then
    echo "Usage: $0 <repository> <label> <title> <body_file>" >&2
    exit 1
fi

REPOSITORY="$1"
LABEL="$2"
TITLE="$3"
BODY_FILE="$4"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

NEW_ISSUE=$(gh issue create --repo "$REPOSITORY" --title "$TITLE" --body-file "$BODY_FILE") || exit 1
echo "  -> issue created: ${NEW_ISSUE}" >&2
NEW_ISSUE_NUMBER=$(echo "$NEW_ISSUE" | grep -oE '[0-9]+$')

gh issue edit "$NEW_ISSUE_NUMBER" --repo "$REPOSITORY" --add-label "$LABEL" >/dev/null 2>&1 \
    || echo "Warning: could not add label $LABEL" >&2

while IFS= read -r member; do
    [ -z "$member" ] && continue
    gh issue edit "$NEW_ISSUE_NUMBER" --repo "$REPOSITORY" --add-assignee "$member" >/dev/null 2>&1 \
        || echo "Warning: could not assign $member (no repo access?)" >&2
done < <("${SCRIPT_DIR}/get_infra_issue_team.sh")

echo "$NEW_ISSUE_NUMBER"
