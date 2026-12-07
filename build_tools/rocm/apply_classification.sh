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
# Applies the classify-nightly-failure skill's (untrusted) output: for every
# failure, ensures/applies its category label and posts a preliminary
# triage comment. For nightly-infra-failure specifically, also posts the
# *terminal* final-report comment and retitles the issue right away -
# that category gets no further automatic analysis at all (the `analyze`
# job never sees it), and collect_claude_debug_targets.sh's own Phase 2
# re-queues any open issue with no rocm-nightly-claude-debug: marker on it
# forever, so this is required for correctness, not polish.
#
# Usage: apply_classification.sh <new_failures_json_file> \
#          <classify_results_json_file> <ci_repo>
#
# Args:
#   new_failures_json_file: the JSON array produced by
#     collect_claude_debug_targets.sh (each element has issue_number,
#     repository, head_sha, run_id, job_id, job_name, step_name,
#     failure_url, base_branch).
#   classify_results_json_file: the raw text classify-nightly-failure
#     produced - expected to be a JSON array of {signature, category,
#     root_cause}, but treated as untrusted input (any entry missing or
#     with an invalid category defaults to nightly-test-failure, never
#     nightly-infra-failure - failing toward more analysis, not less).
#   ci_repo: repository hosting the issues and job logs, "owner/repo".
#
# Output:
#   The input array filtered to drop every nightly-infra-failure entry
#   (nothing left to analyze for those), each surviving element augmented
#   with "category" and "prelim_root_cause", on stdout - feed this straight
#   into the `analyze` job's `strategy.matrix.include`. Diagnostics on
#   stderr.
#
# Exit codes:
#   0: Success
#   1: Error

set -euo pipefail

if [ $# -ne 3 ]; then
    echo "Usage: $0 <new_failures_json_file> <classify_results_json_file> <ci_repo>" >&2
    exit 1
fi

NEW_FAILURES_FILE="$1"
RESULTS_FILE="$2"
CI_REPO="$3"

DEFAULT_CATEGORY="nightly-test-failure"
DEFAULT_ROOT_CAUSE="(automatic classification unavailable - defaulting to ${DEFAULT_CATEGORY} out of caution)"

NEW_FAILURES=$(cat "$NEW_FAILURES_FILE")
NEW_FAILURE_COUNT=$(printf '%s' "$NEW_FAILURES" | jq 'length')
if [ "$NEW_FAILURE_COUNT" -eq 0 ]; then
    echo "No new failures to classify - nothing to do." >&2
    printf '[]\n'
    exit 0
fi

# Untrusted until validated: not a well-formed JSON array at all -> no
# results for anyone, every entry falls back to the safe default below.
RAW_RESULTS=$(cat "$RESULTS_FILE" 2>/dev/null || true)
if ! printf '%s' "$RAW_RESULTS" | jq -e 'type == "array"' >/dev/null 2>&1; then
    echo "Warning: classify output was not a JSON array, defaulting every signature:" >&2
    printf '%s\n' "$RAW_RESULTS" >&2
    RAW_RESULTS='[]'
fi
# Drop any non-object element (e.g. a stray string) before indexing
# .signature/.category below - under `set -e`, a single malformed element
# would otherwise make that jq call itself fail and abort this whole
# script, defaulting nothing instead of just that one bad element.
RAW_RESULTS=$(printf '%s' "$RAW_RESULTS" | jq -c '[.[] | select(type == "object")]')

VALID_CATEGORIES='["nightly-build-failure","nightly-test-failure","nightly-config-failure","nightly-infra-failure"]'

# Only trust a result whose signature is one of this run's own, and whose
# category is one of the 4 literal strings - anything else is discarded
# (the signature falls back to the safe default below instead).
VALID_SIGNATURES=$(printf '%s' "$NEW_FAILURES" | jq -c '[.[] | (.job_name + " / " + .step_name)]')
VALIDATED_RESULTS=$(printf '%s' "$RAW_RESULTS" | jq -c \
    --argjson sigs "$VALID_SIGNATURES" --argjson cats "$VALID_CATEGORIES" '
    [.[] | select(
        (.signature as $s | $sigs | index($s) != null) and
        (.category as $c | $cats | index($c) != null)
    )]
')

label_for() {
    case "$1" in
        nightly-build-failure) echo "d73a4a" ;;
        nightly-test-failure) echo "fbca04" ;;
        nightly-config-failure) echo "0075ca" ;;
        nightly-infra-failure) echo "5319e7" ;;
    esac
}
description_for() {
    case "$1" in
        nightly-build-failure) echo "ROCm nightly CI: the build itself failed to compile/link" ;;
        nightly-test-failure) echo "ROCm nightly CI: a test genuinely failed" ;;
        nightly-config-failure) echo "ROCm nightly CI: pipeline/config error, not an XLA/JAX bug" ;;
        nightly-infra-failure) echo "ROCm nightly CI: CI infrastructure itself is at fault" ;;
    esac
}

ANALYZABLE="[]"

# Process substitution, not a pipe: a `| while read` loop runs in a
# subshell, so ANALYZABLE's accumulation below would be silently lost once
# the loop exits - same pitfall collect_claude_debug_targets.sh's own
# comments call out.
while IFS= read -r FAILURE; do
    ISSUE_NUMBER=$(printf '%s' "$FAILURE" | jq -r '.issue_number')
    JOB_NAME=$(printf '%s' "$FAILURE" | jq -r '.job_name')
    STEP_NAME=$(printf '%s' "$FAILURE" | jq -r '.step_name')
    SIGNATURE="${JOB_NAME} / ${STEP_NAME}"

    MATCH=$(printf '%s' "$VALIDATED_RESULTS" | jq -c --arg s "$SIGNATURE" '[.[] | select(.signature == $s)] | .[0] // empty')
    if [ -n "$MATCH" ]; then
        CATEGORY=$(printf '%s' "$MATCH" | jq -r '.category')
        ROOT_CAUSE=$(printf '%s' "$MATCH" | jq -r '.root_cause')
    else
        echo "  -> no valid classification for '${SIGNATURE}', defaulting to ${DEFAULT_CATEGORY}" >&2
        CATEGORY="$DEFAULT_CATEGORY"
        ROOT_CAUSE="$DEFAULT_ROOT_CAUSE"
    fi
    echo "Classified '${SIGNATURE}' (issue #${ISSUE_NUMBER}) as ${CATEGORY}" >&2

    gh label create "$CATEGORY" --repo "$CI_REPO" --force \
        --color "$(label_for "$CATEGORY")" --description "$(description_for "$CATEGORY")" \
        >/dev/null 2>&1 \
        || echo "Warning: could not create/update label ${CATEGORY}" >&2
    gh issue edit "$ISSUE_NUMBER" --repo "$CI_REPO" --add-label "$CATEGORY" >/dev/null 2>&1 \
        || echo "Warning: could not label #${ISSUE_NUMBER}" >&2

    PRELIM_BODY="**Category:** ${CATEGORY}
**Possible root cause (preliminary, unverified):** ${ROOT_CAUSE}

Full analysis in progress and will follow as a separate comment when done."
    gh issue comment "$ISSUE_NUMBER" --repo "$CI_REPO" --body "$PRELIM_BODY" >/dev/null \
        || echo "Warning: could not post preliminary comment on #${ISSUE_NUMBER}" >&2

    if [ "$CATEGORY" = "nightly-infra-failure" ]; then
        # Terminal for this category - nothing in XLA/JAX code to fix, so
        # post the final report right away instead of waiting on a
        # downstream job that will never run for this entry.
        FINAL_BODY="<!-- rocm-nightly-claude-debug:${SIGNATURE} -->
**Category:** ${CATEGORY}
**Outcome:** Not resolved

**Possible root cause (preliminary, unverified):** ${ROOT_CAUSE}

Classified as a CI-infrastructure failure - nothing in XLA/JAX code to fix,
so no further automatic code-level analysis is performed for this category.
If this doesn't look infra-related, post a new comment starting with
\`@claude re-investigate this, I don't think it's infra\` and a human can
redirect it."
        gh issue comment "$ISSUE_NUMBER" --repo "$CI_REPO" --body "$FINAL_BODY" >/dev/null \
            || echo "Warning: could not post final report on #${ISSUE_NUMBER}" >&2

        TITLE_SUMMARY=$(printf '%s' "$ROOT_CAUSE" | head -n1 | cut -c1-80)
        gh issue edit "$ISSUE_NUMBER" --repo "$CI_REPO" \
            --title "${TITLE_SUMMARY} (${SIGNATURE})" >/dev/null 2>&1 \
            || echo "Warning: could not retitle #${ISSUE_NUMBER}" >&2
        continue
    fi

    AUGMENTED=$(printf '%s' "$FAILURE" | jq -c --arg cat "$CATEGORY" --arg rc "$ROOT_CAUSE" \
        '. + {category: $cat, prelim_root_cause: $rc}')
    ANALYZABLE=$(printf '%s' "$ANALYZABLE" | jq -c --argjson a "$AUGMENTED" '. + [$a]')
done < <(printf '%s' "$NEW_FAILURES" | jq -c '.[]')

printf '%s\n' "$ANALYZABLE"
