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
# Prepares the input for the classify-nightly-failure skill: just the log
# excerpt for every one of this run's new failures, nothing else - the
# skill's own instructions (what the four categories mean) live in its own
# SKILL.md, not here.
#
# Usage: collect_classify_input.sh <new_failures_json_file> <ci_repo> \
#          <data_out_file>
#
# Args:
#   new_failures_json_file: path to a JSON file holding the array produced
#     by collect_claude_debug_targets.sh (each element has at least job_id,
#     job_name, step_name).
#   ci_repo: repository hosting the job logs, "owner/repo".
#   data_out_file: where to write the comparison data - this is the exact
#     file the classify-nightly-failure skill reads as its own INPUT_FILE
#     argument.
#
# Output: nothing on stdout; writes data_out_file. Writes an empty file if
# there are no failures to classify - the caller should treat that as "skip
# the Claude step entirely".
#
# Exit codes:
#   0: Success (including "nothing to classify")
#   1: Error

set -euo pipefail

if [ $# -ne 3 ]; then
    echo "Usage: $0 <new_failures_json_file> <ci_repo> <data_out_file>" >&2
    exit 1
fi

NEW_FAILURES_FILE="$1"
CI_REPO="$2"
DATA_OUT="$3"

# More than collect_duplicate_candidates.sh's own 150-line excerpt:
# classify needs to actually *see* an error signature well enough to sort it
# into a category, not just match a known one against a short snippet.
LOG_EXCERPT_LINES=200

: > "$DATA_OUT"

NEW_FAILURES=$(cat "$NEW_FAILURES_FILE")
NEW_FAILURE_COUNT=$(printf '%s' "$NEW_FAILURES" | jq 'length')
if [ "$NEW_FAILURE_COUNT" -eq 0 ]; then
    echo "No new failures to classify - nothing to do." >&2
    exit 0
fi

echo "Preparing classification input for ${NEW_FAILURE_COUNT} failure(s)." >&2

# Short, tail-biased excerpt of a failing job's own log - same shape as
# collect_duplicate_candidates.sh's own log_excerpt helper, just a longer
# window.
log_excerpt() {
    local JOB_ID="$1"
    gh api --allow-escape-sequences "/repos/${CI_REPO}/actions/jobs/${JOB_ID}/logs" \
        | tr -d '\r' \
        | tail -n "$LOG_EXCERPT_LINES"
}

{
    echo "=== Failures to classify ==="
    echo
} >> "$DATA_OUT"

printf '%s' "$NEW_FAILURES" | jq -c '.[]' | while IFS= read -r FAILURE; do
    JOB_ID=$(printf '%s' "$FAILURE" | jq -r '.job_id')
    JOB_NAME=$(printf '%s' "$FAILURE" | jq -r '.job_name')
    STEP_NAME=$(printf '%s' "$FAILURE" | jq -r '.step_name')
    SIGNATURE="${JOB_NAME} / ${STEP_NAME}"

    {
        echo "--- Signature: ${SIGNATURE} ---"
        echo "Log excerpt (last ${LOG_EXCERPT_LINES} lines):"
        echo '```'
        log_excerpt "$JOB_ID" || echo "(log unavailable)"
        echo '```'
        echo
    } >> "$DATA_OUT"
done
