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
# Keeps one GitHub status issue per RBE cluster up to date with the findings of
# the node health checks, fully deterministic - no LLM involved. The open issue
# of the cluster is updated; if there is none (never created, or closed), one is
# created as soon as there is a finding.
#
#   - The issue body is rewritten on every run: one row per node and kind of
#     problem, kept for RETENTION_DAYS after it was last seen. The rows are
#     also stored in a hidden comment of the body, which the next run reads, so
#     manual edits of the body are lost.
#   - A comment with the details is added only for something new: a new row, a
#     problem that came back, or a different action or log on a known one.
#
# Usage: report_node_health_findings.sh <cluster> <findings_jsonl_file> \
#            <complete|incomplete> <workflow_run_url>
#
# Args:
#   cluster:             engflow | buildbarn
#   findings_jsonl_file: findings of that cluster's check. If the file does not
#                        exist the check did not run and nothing is done.
#   complete|incomplete: "incomplete" if the check failed part way, so a missing
#                        finding does not mean the problem is gone
#
# Env:
#   RETENTION_DAYS:    see above (default: 7)
#   MAX_ROWS:          rows kept, to stay within GitHub's body size limit
#                      (default: 50)
#   IH_OVERFLOW_ISSUE: ROCm/xla issue that also gets the interrupts recorded
#                      at an IH ring overflow (default: 1848)
#
# Exit codes:
#   0: Success (including "nothing to report")
#   1: Error

set -euo pipefail

if [ $# -ne 4 ]; then
    echo "Usage: $0 <cluster> <findings_jsonl_file> <complete|incomplete> <workflow_run_url>" >&2
    exit 1
fi

CLUSTER="$1"
FINDINGS_FILE="$2"
CHECK_STATUS="$3"
WORKFLOW_URL="$4"

case "$CLUSTER" in
    engflow) CLUSTER_NAME="EngFlow" ;;
    buildbarn) CLUSTER_NAME="Buildbarn" ;;
    *) echo "error: unknown cluster '$CLUSTER'" >&2; exit 1 ;;
esac
case "$CHECK_STATUS" in
    complete | incomplete) ;;
    *) echo "error: check status must be complete or incomplete" >&2; exit 1 ;;
esac

CI_REPO="ROCm/xla"
LABEL="rbe-node-health"
RETENTION_DAYS="${RETENTION_DAYS:-7}"
MAX_ROWS="${MAX_ROWS:-50}"
IH_OVERFLOW_ISSUE="${IH_OVERFLOW_ISSUE:-1848}"
MARKER="<!-- rbe-node-health-status:${CLUSTER} -->"
STATE_PREFIX="<!-- rbe-node-health-state:"
TITLE="RBE GPU Node Health: ${CLUSTER_NAME}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -f "$FINDINGS_FILE" ]; then
    echo "${CLUSTER_NAME} nodes were not checked, leaving its issue as it is." >&2
    exit 0
fi

WORK_DIR=$(mktemp -d)
trap 'rm -rf "$WORK_DIR"' EXIT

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
    } > "${WORK_DIR}/ih_overflow_comment.md"
    gh issue comment "$IH_OVERFLOW_ISSUE" --repo "$CI_REPO" --body-file "${WORK_DIR}/ih_overflow_comment.md"
}

# Adds to every finding its row key and a signature telling apart different
# occurrences in the same row.
: > "${WORK_DIR}/findings.jsonl"
while IFS= read -r FINDING; do
    [ -z "$FINDING" ] && continue

    SIGNATURE=$(jq -r 'if .kind == "dmesg_log" then .log_snippet // ""
                       elif .kind == "stuck_action" then .docker_command // ""
                       else .pod end' <<< "$FINDING" | sha1sum | cut -c1-12)
    jq -c --arg sig "$SIGNATURE" '. + {key: "\(.node)|\(.kind)", sig: $sig}' \
        <<< "$FINDING" >> "${WORK_DIR}/findings.jsonl"

    IH_EVENTS=$(jq -r '.ih_events // empty' <<< "$FINDING")
    if [ -n "$IH_EVENTS" ]; then
        report_ih_overflow "$(jq -r '.node' <<< "$FINDING")" "$IH_EVENTS" \
            || echo "Warning: could not comment on issue ${IH_OVERFLOW_ISSUE}" >&2
    fi
done < "$FINDINGS_FILE"

ISSUE=$("${SCRIPT_DIR}/get_issue_by_marker.sh" "$CI_REPO" "$LABEL" "$MARKER")
if [ -z "$ISSUE" ] && [ ! -s "${WORK_DIR}/findings.jsonl" ]; then
    echo "No ${CLUSTER_NAME} findings and no open status issue, nothing to do." >&2
    exit 0
fi

echo '[]' > "${WORK_DIR}/old_rows.json"
if [ -n "$ISSUE" ]; then
    BODY=$(gh issue view "$ISSUE" --repo "$CI_REPO" --json body --jq '.body')
    STATE=$(tr -d '\r' <<< "$BODY" | sed -n "s/^${STATE_PREFIX}\(.*\) -->\$/\1/p")
    if [ -n "$STATE" ]; then
        base64 -d <<< "$STATE" > "${WORK_DIR}/old_rows.json"
    fi
fi

NOW=$(date -u +%Y-%m-%dT%H:%M:%SZ)

# Merges this run's findings into the rows of the previous run.
jq -s --slurpfile old "${WORK_DIR}/old_rows.json" \
    --arg now "$NOW" --arg status "$CHECK_STATUS" \
    --argjson days "$RETENTION_DAYS" --argjson max "$MAX_ROWS" '
    ($old[0] | map({(.key): .}) | add // {}) as $prev
    | (group_by(.key) | map(
        .[0] as $f
        | $prev[$f.key] as $p
        | (map(.sig) | unique) as $sigs
        | {
            key: $f.key, node: $f.node, kind: $f.kind, pod: $f.pod,
            detail: ($f.detail[:200] + (if length > 1 then " (+\(length - 1) more)" else "" end)),
            first_seen: (if $p != null and $p.active then $p.first_seen else $now end),
            last_seen: $now,
            active: true,
            sigs: $sigs[:10],
            new: ($p == null or ($p.active | not) or (($sigs[:10] - $p.sigs) | length > 0))
          })) as $current
    | ($current | map(.key)) as $seen
    | ($old[0]
        | map(select(.key as $k | $seen | index([$k]) | not))
        | map(if $status == "complete" then .active = false else . end)
        | map(select(.active or (.last_seen | fromdateiso8601) > (($now | fromdateiso8601) - $days * 86400)))
      ) as $kept
    | ($current + $kept)
    | sort_by([.active, .last_seen]) | reverse
    | .[:$max]
' "${WORK_DIR}/findings.jsonl" > "${WORK_DIR}/rows.json"

{
    echo "$MARKER"
    echo "${STATE_PREFIX}$(jq -c 'map(del(.new))' "${WORK_DIR}/rows.json" | base64 -w0) -->"
    echo "## ${TITLE}"
    echo
    echo "Updated automatically by the infra monitor, manual edits are overwritten."
    echo
    echo "**Last check:** ${NOW} ([run](${WORKFLOW_URL}))"
    if [ "$CHECK_STATUS" = "incomplete" ]; then
        echo
        echo "> [!WARNING]"
        echo "> The last check failed part way, so some statuses may be out of date."
    fi
    echo
    jq -r --arg days "$RETENTION_DAYS" '
        def kind_title: {
            stuck_action: "stuck action", stuck_d_state: "D-state process",
            wedged_executor: "wedged executor", stuck_terminating: "pod stuck Terminating",
            dmesg_log: "dmesg failure"
        }[.] // .;
        def cell: gsub("[\r\n]+"; " ") | gsub("\\|"; "\\|") | gsub("<"; "&lt;");
        ([.[] | select(.active) | .node] | unique | length) as $unhealthy
        | (if $unhealthy == 0 then "No problem found on any node."
           else "**Nodes with a problem:** \($unhealthy)" end),
          (if length == 0 then empty else
            "",
            "| Status | Node | Problem | First seen | Last seen | Detail |",
            "|---|---|---|---|---|---|",
            (.[] | "| \(if .active then "🔴 active" else "⚪ not seen" end) | \(.node) | \(.kind | kind_title) | \(.first_seen) | \(.last_seen) | \(.detail | cell) |"),
            "",
            "Problems not seen for \($days) days are removed. Logs are in the comments."
          end)
    ' "${WORK_DIR}/rows.json"
    echo
    echo "cc @ROCm/ai-fw-openxla"
} > "${WORK_DIR}/body.md"

if [ -z "$ISSUE" ]; then
    "${SCRIPT_DIR}/ensure_issue_label.sh" "$CI_REPO" "$LABEL" 5319e7 \
        "RBE GPU node health (stuck jobs / dmesg failures)"
    ISSUE=$("${SCRIPT_DIR}/create_tracked_issue.sh" "$CI_REPO" "$LABEL" "$TITLE" "${WORK_DIR}/body.md")
    UPDATE_BODY=""
else
    UPDATE_BODY=1
fi

# Comments go first: if one fails the body keeps the old rows, and the next run
# posts it again.
jq -r '.[] | select(.new) | .key' "${WORK_DIR}/rows.json" > "${WORK_DIR}/new_keys"
while IFS= read -r FINDING; do
    grep -qxF -- "$(jq -r '.key' <<< "$FINDING")" "${WORK_DIR}/new_keys" || continue

    {
        jq -r '"### \(.node): \(.kind)",
               "",
               "**Pod:** \(.pod)",
               (if .docker_command then "**Docker command:** `\(.docker_command)`" else empty end),
               (if .stuck_since then "**Stuck since:** \(.stuck_since)" else empty end),
               "**Detail:** \(.detail)",
               (if .log_snippet then "", "```", .log_snippet, "```" else empty end),
               (if .ih_events then "", .ih_events else empty end)' <<< "$FINDING"
        echo
        echo "Monitoring run: ${WORKFLOW_URL}"
    } > "${WORK_DIR}/comment.md"
    gh issue comment "$ISSUE" --repo "$CI_REPO" --body-file "${WORK_DIR}/comment.md" >&2
done < "${WORK_DIR}/findings.jsonl"

if [ -n "$UPDATE_BODY" ]; then
    gh issue edit "$ISSUE" --repo "$CI_REPO" --body-file "${WORK_DIR}/body.md" >&2
fi
echo "${CLUSTER_NAME} status is on issue #${ISSUE}." >&2
