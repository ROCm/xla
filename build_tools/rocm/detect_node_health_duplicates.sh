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
# Duplicate-detection pass over check_rbe_node_health.sh's JSON Lines
# findings, split out of report_node_health_findings.sh so that step only
# ever has to post a comment or create an issue - never decide where. Fully
# deterministic - no LLM involved, same dedup rules as before:
#
#   - Exact match: a persistent finding (stuck_action, stuck_d_state,
#     wedged_executor, stuck_terminating) whose own "<node>:<kind>" marker
#     is already on an OPEN issue - the same stuck condition is still there.
#   - Node match: no exact match (always true for dmesg_log, which is by
#     construction about lines no previous run could have seen), but the
#     node already has some other OPEN issue tracking it (any kind) - a
#     different problem on an already-ticketed node, so it belongs as a
#     comment there instead of its own issue.
#   - No match: node has no open issue at all - a brand new one is needed.
#
# Usage: detect_node_health_duplicates.sh <findings_jsonl_file>
#
# Output:
#   One compact JSON object per input finding (JSON Lines) on stdout, same
#   shape as the input plus:
#     match_type:         "exact_kind" | "node" | "none"
#     target_issue_number: issue number to report into, or "" if none
#     target_issue_url:    full issue URL to report into, or "" if none
#   Nothing on stdout if the input is empty. Diagnostics on stderr.
#
# Exit codes:
#   0: Success (including "no findings")
#   1: Error

set -euo pipefail

if [ $# -ne 1 ]; then
    echo "Usage: $0 <findings_jsonl_file>" >&2
    exit 1
fi

FINDINGS_FILE="$1"

CI_REPO="ROCm/xla"
LABEL="rbe-node-health"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -s "$FINDINGS_FILE" ]; then
    echo "No findings to deduplicate." >&2
    exit 0
fi

while IFS= read -r FINDING; do
    [ -z "$FINDING" ] && continue

    KIND=$(jq -r '.kind' <<< "$FINDING")
    NODE=$(jq -r '.node' <<< "$FINDING")
    LOG_SNIPPET=$(jq -r '.log_snippet // empty' <<< "$FINDING")

    if [ "$KIND" = "dmesg_log" ]; then
        MARKER_SUFFIX="dmesg:$(printf '%s' "$LOG_SNIPPET" | sha1sum | cut -c1-12)"
    else
        MARKER_SUFFIX="$KIND"
    fi
    MARKER="<!-- rbe-node-health:${NODE}:${MARKER_SUFFIX} -->"
    NODE_MARKER="<!-- rbe-node-health-node:${NODE} -->"

    MATCH_TYPE="none"
    TARGET_ISSUE=""

    if [ "$KIND" != "dmesg_log" ]; then
        TARGET_ISSUE=$("${SCRIPT_DIR}/get_issue_by_marker.sh" "$CI_REPO" "$LABEL" "$MARKER")
        [ -n "$TARGET_ISSUE" ] && MATCH_TYPE="exact_kind"
    fi

    if [ -z "$TARGET_ISSUE" ]; then
        TARGET_ISSUE=$("${SCRIPT_DIR}/get_issue_by_marker.sh" "$CI_REPO" "$LABEL" "$NODE_MARKER")
        [ -n "$TARGET_ISSUE" ] && MATCH_TYPE="node"
    fi

    TARGET_URL=""
    [ -n "$TARGET_ISSUE" ] && TARGET_URL="https://github.com/${CI_REPO}/issues/${TARGET_ISSUE}"

    echo "  [$NODE] $KIND -> match_type=$MATCH_TYPE target=${TARGET_ISSUE:-<new>}" >&2

    jq -c --arg mt "$MATCH_TYPE" --arg tn "$TARGET_ISSUE" --arg tu "$TARGET_URL" \
        '. + {match_type: $mt, target_issue_number: $tn, target_issue_url: $tu}' \
        <<< "$FINDING"
done < "$FINDINGS_FILE"
