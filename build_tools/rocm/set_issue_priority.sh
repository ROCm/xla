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
# Set an issue's priority:Px label, removing every other priority:P* label.
#
# Usage: set_issue_priority.sh <repository> <issue_number> <P0|P1|P2|P3>
#
# Exit codes:
#   0: Label set
#   1: Usage error, or the label could not be set

set -uo pipefail

if [ $# -ne 3 ]; then
    echo "Usage: $0 <repository> <issue_number> <P0|P1|P2|P3>" >&2
    exit 1
fi

REPOSITORY="$1"
ISSUE_NUMBER="$2"
PRIORITY="$3"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

case "$PRIORITY" in
    P0) COLOR="b60205"; DESCRIPTION="Infra monitor priority: blocks the nightly, fix now" ;;
    P1) COLOR="d93f0b"; DESCRIPTION="Infra monitor priority: real regression, fix this week" ;;
    P2) COLOR="fbca04"; DESCRIPTION="Infra monitor priority: important, not urgent" ;;
    P3) COLOR="c5def5"; DESCRIPTION="Infra monitor priority: low impact or one-off" ;;
    *) echo "Invalid priority '${PRIORITY}', expected P0..P3" >&2; exit 1 ;;
esac

"${SCRIPT_DIR}/ensure_issue_label.sh" "$REPOSITORY" "priority:${PRIORITY}" "$COLOR" "$DESCRIPTION"

EDIT_ARGS=(--add-label "priority:${PRIORITY}")
while IFS= read -r LABEL; do
    case "$LABEL" in
        "priority:${PRIORITY}") ;;
        priority:P*) EDIT_ARGS+=(--remove-label "$LABEL") ;;
    esac
done < <(gh issue view "$ISSUE_NUMBER" --repo "$REPOSITORY" --json labels -q '.labels[].name' 2>/dev/null)

gh issue edit "$ISSUE_NUMBER" --repo "$REPOSITORY" "${EDIT_ARGS[@]}" >/dev/null 2>&1 || {
    echo "Warning: could not set priority:${PRIORITY} on #${ISSUE_NUMBER}" >&2
    exit 1
}
