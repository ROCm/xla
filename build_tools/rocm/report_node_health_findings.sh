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
# fully deterministic - no LLM involved.
#
# A persistent finding (stuck_action, stuck_d_state, wedged_executor,
# stuck_terminating) is keyed by "<node>:<kind>": the same stuck condition is
# expected to still be there on the next hourly run, so instead of a fresh
# issue every run, a still-open issue carrying that marker gets a follow-up
# comment. A dmesg_log finding is, by construction, about lines no previous
# run could have seen (check_rbe_node_health.sh only reads the ring buffer
# since the last successful monitor run), so it always gets its own new
# issue - keyed by "<node>:dmesg:<sha1 of the snippet>" purely for
# traceability, not for dedup.
#
# Usage: report_node_health_findings.sh <findings_jsonl_file> <workflow_run_url>
#
# Exit codes:
#   0: Success (including "no findings to report")
#   1: Error

set -euo pipefail

if [ $# -ne 2 ]; then
    echo "Usage: $0 <findings_jsonl_file> <workflow_run_url>" >&2
    exit 1
fi

FINDINGS_FILE="$1"
WORKFLOW_URL="$2"

CI_REPO="ROCm/xla"
LABEL="rbe-node-health"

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

while IFS= read -r FINDING; do
    [ -z "$FINDING" ] && continue

    KIND=$(jq -r '.kind' <<< "$FINDING")
    NODE=$(jq -r '.node' <<< "$FINDING")
    POD=$(jq -r '.pod' <<< "$FINDING")
    DOCKER_COMMAND=$(jq -r '.docker_command // empty' <<< "$FINDING")
    STUCK_SINCE=$(jq -r '.stuck_since // empty' <<< "$FINDING")
    DETAIL=$(jq -r '.detail' <<< "$FINDING")
    LOG_SNIPPET=$(jq -r '.log_snippet // empty' <<< "$FINDING")

    KIND_TITLE=$(kind_title "$KIND")
    echo "Processing finding: ${KIND} on ${NODE} (${POD})" >&2

    if [ "$KIND" = "dmesg_log" ]; then
        MARKER_SUFFIX="dmesg:$(printf '%s' "$LOG_SNIPPET" | sha1sum | cut -c1-12)"
    else
        MARKER_SUFFIX="$KIND"
    fi
    MARKER="<!-- rbe-node-health:${NODE}:${MARKER_SUFFIX} -->"

    TITLE="RBE Node Health: ${KIND_TITLE} on ${NODE}"

    {
        echo "$MARKER"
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
        echo
        echo "- Detected by monitoring run: ${WORKFLOW_URL}"
        echo "- Detected: $(date -u +"%Y-%m-%d %H:%M:%S UTC")"
        echo
        echo "cc @ROCm/ai-fw-openxla"
    } > /tmp/rbe_node_health_body.txt

    if [ "$KIND" = "dmesg_log" ]; then
        # Always new - see header comment on why this kind is never deduped.
        "${SCRIPT_DIR}/create_tracked_issue.sh" "$CI_REPO" "$LABEL" "$TITLE" /tmp/rbe_node_health_body.txt >/dev/null
        continue
    fi

    EXISTING_ISSUE=$("${SCRIPT_DIR}/get_issue_by_marker.sh" "$CI_REPO" "$LABEL" "$MARKER")

    if [ -n "$EXISTING_ISSUE" ]; then
        echo "  -> still ongoing, commenting on existing issue #${EXISTING_ISSUE}" >&2
        {
            echo "Still ongoing as of $(date -u +"%Y-%m-%d %H:%M:%S UTC")."
            echo
            echo "**Detail:** ${DETAIL}"
            [ -n "$DOCKER_COMMAND" ] && echo "**Docker command:** \`${DOCKER_COMMAND}\`"
            echo
            echo "Monitoring run: ${WORKFLOW_URL}"
        } > /tmp/rbe_node_health_comment.txt
        gh issue comment "$EXISTING_ISSUE" --repo "$CI_REPO" --body-file /tmp/rbe_node_health_comment.txt
    else
        "${SCRIPT_DIR}/create_tracked_issue.sh" "$CI_REPO" "$LABEL" "$TITLE" /tmp/rbe_node_health_body.txt >/dev/null
    fi
done < "$FINDINGS_FILE"
