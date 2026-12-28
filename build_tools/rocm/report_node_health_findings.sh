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
# Turns check_rbe_node_health.sh's JSON Lines findings into GitHub issues,
# fully deterministic - no LLM involved. Purely mechanical: every dedup
# decision (whether this finding is the same stuck condition still ongoing,
# a different problem on an already-ticketed node, or genuinely new) was
# already made by detect_node_health_duplicates.sh, which this script
# expects to have been run first - each input line already carries
# match_type/target_issue_number/target_issue_url, so this script never
# itself searches for an existing issue; it only acts on where it's told
# to report.
#
# Usage: report_node_health_findings.sh <resolved_findings_jsonl_file> <workflow_run_url>
#
# Env:
#   IH_OVERFLOW_ISSUE: ROCm/xla issue that also gets the interrupts recorded
#                      at an IH ring overflow (default: 1848)
#
# Exit codes:
#   0: Success (including "no findings to report")
#   1: Error

set -euo pipefail

if [ $# -ne 2 ]; then
    echo "Usage: $0 <resolved_findings_jsonl_file> <workflow_run_url>" >&2
    exit 1
fi

FINDINGS_FILE="$1"
WORKFLOW_URL="$2"

CI_REPO="ROCm/xla"
LABEL="rbe-node-health"
IH_OVERFLOW_ISSUE="${IH_OVERFLOW_ISSUE:-1848}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -s "$FINDINGS_FILE" ]; then
    echo "No findings to report." >&2
    exit 0
fi

"${SCRIPT_DIR}/ensure_issue_label.sh" "$CI_REPO" "$LABEL" 5319e7 \
    "actinolite RBE GPU cluster node health (stuck jobs / dmesg failures)"

kind_title() {
    case "$1" in
        stuck_action) echo "stuck action" ;;
        stuck_d_state) echo "D-state process" ;;
        wedged_executor) echo "wedged executor" ;;
        stuck_terminating) echo "pod stuck Terminating" ;;
        dmesg_log) echo "dmesg failure" ;;
        *) echo "$1" ;;
    esac
}

# Also posts the interrupts recorded at an IH ring overflow on the issue that
# investigates the overflows. The monitoring windows of consecutive runs can
# overlap, so a capture that is already there is skipped.
report_ih_overflow() {
    local node="$1" events="$2"
    local capture marker comments
    capture=$(grep -oE '\(capture `[^`]+`\)' <<< "$events" | tail -1) || return 0
    marker="<!-- ih-overflow:$(printf '%s %s' "$node" "$capture" | sha1sum | cut -c1-12) -->"

    comments=$(gh issue view "$IH_OVERFLOW_ISSUE" --repo "$CI_REPO" --json comments \
        --jq '.comments[].body') || return 1
    if [[ "$comments" == *"$marker"* ]]; then
        echo "  -> capture already on issue ${IH_OVERFLOW_ISSUE}" >&2
        return 0
    fi
    {
        echo "$marker"
        echo "The RBE node health check found an IH ring overflow."
        echo
        echo "$events"
        echo
        echo "Monitoring run: ${WORKFLOW_URL}"
    } > /tmp/ih_overflow_comment.txt
    gh issue comment "$IH_OVERFLOW_ISSUE" --repo "$CI_REPO" --body-file /tmp/ih_overflow_comment.txt
}

while IFS= read -r FINDING; do
    [ -z "$FINDING" ] && continue

    KIND=$(jq -r '.kind' <<< "$FINDING")
    NODE=$(jq -r '.node' <<< "$FINDING")
    POD=$(jq -r '.pod' <<< "$FINDING")
    DOCKER_COMMAND=$(jq -r '.docker_command // empty' <<< "$FINDING")
    STUCK_SINCE=$(jq -r '.stuck_since // empty' <<< "$FINDING")
    DETAIL=$(jq -r '.detail' <<< "$FINDING")
    LOG_SNIPPET=$(jq -r '.log_snippet // empty' <<< "$FINDING")
    IH_EVENTS=$(jq -r '.ih_events // empty' <<< "$FINDING")
    MATCH_TYPE=$(jq -r '.match_type // "none"' <<< "$FINDING")
    TARGET_ISSUE_URL=$(jq -r '.target_issue_url // empty' <<< "$FINDING")

    KIND_TITLE=$(kind_title "$KIND")
    echo "Processing finding: ${KIND} on ${NODE} (${POD}) - match_type=${MATCH_TYPE}" >&2

    if [ -n "$IH_EVENTS" ]; then
        report_ih_overflow "$NODE" "$IH_EVENTS" \
            || echo "Warning: could not comment on issue ${IH_OVERFLOW_ISSUE}" >&2
    fi

    if [ "$MATCH_TYPE" = "exact_kind" ]; then
        echo "  -> still ongoing, commenting on existing issue ${TARGET_ISSUE_URL}" >&2
        {
            echo "Still ongoing as of $(date -u +"%Y-%m-%d %H:%M:%S UTC")."
            echo
            echo "**Detail:** ${DETAIL}"
            [ -n "$DOCKER_COMMAND" ] && echo "**Docker command:** \`${DOCKER_COMMAND}\`"
            echo
            echo "Monitoring run: ${WORKFLOW_URL}"
        } > /tmp/rbe_node_health_comment.txt
        gh issue comment "$TARGET_ISSUE_URL" --body-file /tmp/rbe_node_health_comment.txt
        continue
    fi

    if [ "$MATCH_TYPE" = "node" ]; then
        echo "  -> node already has an open issue, commenting on ${TARGET_ISSUE_URL}" >&2
        {
            echo "Detected a new issue on this node (${NODE}): ${KIND_TITLE}."
            echo
            echo "**Detail:** ${DETAIL}"
            [ -n "$DOCKER_COMMAND" ] && echo "**Docker command:** \`${DOCKER_COMMAND}\`"
            [ -n "$STUCK_SINCE" ] && echo "**Stuck since:** ${STUCK_SINCE} UTC"
            if [ -n "$LOG_SNIPPET" ]; then
                echo
                echo '```'
                echo "$LOG_SNIPPET"
                echo '```'
            fi
            if [ -n "$IH_EVENTS" ]; then
                echo
                echo "$IH_EVENTS"
            fi
            echo
            echo "Monitoring run: ${WORKFLOW_URL}"
        } > /tmp/rbe_node_health_comment.txt
        gh issue comment "$TARGET_ISSUE_URL" --body-file /tmp/rbe_node_health_comment.txt
        continue
    fi

    # match_type == "none" (or missing/unrecognized - fail safe to creating
    # a new issue rather than silently dropping a real finding): genuinely
    # new, carries both markers so a later run can match it either way.
    MARKER="<!-- rbe-node-health:${NODE}:$([ "$KIND" = "dmesg_log" ] && echo "dmesg:$(printf '%s' "$LOG_SNIPPET" | sha1sum | cut -c1-12)" || echo "$KIND") -->"
    NODE_MARKER="<!-- rbe-node-health-node:${NODE} -->"
    TITLE="RBE Node Health: ${KIND_TITLE} on ${NODE}"

    {
        echo "$MARKER"
        echo "$NODE_MARKER"
        echo "## RBE Node Health: ${KIND_TITLE}"
        echo
        echo "**Node:** ${NODE}"
        echo "**Pod:** ${POD}"
        [ -n "$DOCKER_COMMAND" ] && echo "**Docker command:** \`${DOCKER_COMMAND}\`"
        [ -n "$STUCK_SINCE" ] && echo "**Stuck since:** ${STUCK_SINCE} UTC"
        echo "**Detail:** ${DETAIL}"
        if [ -n "$LOG_SNIPPET" ]; then
            echo
            echo '```'
            echo "$LOG_SNIPPET"
            echo '```'
        fi
        if [ -n "$IH_EVENTS" ]; then
            echo
            echo "$IH_EVENTS"
        fi
        echo
        echo "- Detected by monitoring run: ${WORKFLOW_URL}"
        echo "- Detected: $(date -u +"%Y-%m-%d %H:%M:%S UTC")"
        echo
        echo "cc @ROCm/ai-fw-openxla"
    } > /tmp/rbe_node_health_body.txt

    "${SCRIPT_DIR}/create_tracked_issue.sh" "$CI_REPO" "$LABEL" "$TITLE" /tmp/rbe_node_health_body.txt >/dev/null
done < "$FINDINGS_FILE"
