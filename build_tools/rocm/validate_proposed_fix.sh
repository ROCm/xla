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
# Deterministic replacement for asking an agent to verify a proposed fix,
# for the fully-automatic pipeline only (a human's own `@claude verify this`
# still goes through the respond-to-mention skill, which can also act on
# arbitrary custom instructions this script can't). Once a candidate fix
# exists as a plain diff plus a structured description of the exact command
# that originally failed, applying it and reading bazel's own exit code is
# entirely mechanical - no model judgment is needed to run the same
# reproduce -> apply -> revert cycle respond-to-mention's Steps 2-4 already
# documented.
#
# Must run on the `build-only-xla` host with the `rocmless-debug` container
# already started (same precondition claude_issue_triage.yml's own
# container-invoking steps have) - every bazel/run_xla_ci_build.sh
# invocation is wrapped in `docker exec rocmless-debug ...` per the
# rocm-build-safety skill's rules, reimplemented here in bash since no agent
# is present to read that skill.
#
# Usage: validate_proposed_fix.sh <repro_command_json> <patch_file> <outcome_out_file>
#
# Args:
#   repro_command_json: the claude_repro_command.json analyze-and-propose-fix
#     wrote - {"kind": "test|build", "command": "...", "target": "...",
#     "flags": [...]}. flags must NOT already include
#     --strategy=TestRunner=remote,local or the rocm_rbe host-override
#     flags - this script adds those itself, unconditionally. If command is
#     the bare "bazel" (as opposed to run_xla_ci_build.sh, which adds its
#     own subcommand), this script also splices in "$kind" ("test" or
#     "build") as bazel's subcommand itself.
#   patch_file: the claude_fix.patch to validate - a plain `git diff`
#     against the exact commit already checked out in the current working
#     directory.
#   outcome_out_file: where to write exactly one of the five literal
#     outcome strings below.
#
# Output (outcome_out_file, exactly one line, one of):
#   never_reproduced    - the unmodified tree already passed; nothing to
#                          differentially validate against.
#   patch_out_of_scope  - the patch touches AGENTS.md or .claude/, which
#                          belong to this pipeline's own tooling overlay,
#                          never a real fix (see below).
#   patch_apply_failed  - the patch no longer applies cleanly to this exact
#                          commit (should essentially never happen).
#   fix_insufficient     - applying the fix did not make the target pass.
#   not_caused_by_fix    - still green even after reverting the fix, so the
#                          earlier green wasn't caused by it.
#   verified             - full red -> green -> red cycle confirmed; the fix
#                          is re-applied in the working tree on exit.
#
# Exit codes:
#   0: one of the five outcomes above was reached and written (a "clean"
#      conclusion either way, not necessarily a passing fix)
#   1: a genuine infrastructure problem unrelated to the fix itself
#      (bad arguments, container unreachable, malformed JSON, etc.) - the
#      caller should treat this as a real job failure, not a validation
#      outcome.

set -uo pipefail

if [ $# -ne 3 ]; then
    echo "Usage: $0 <repro_command_json> <patch_file> <outcome_out_file>" >&2
    exit 1
fi

REPRO_JSON="$1"
PATCH_FILE="$2"
OUTCOME_OUT="$3"

if ! jq empty "$REPRO_JSON" >/dev/null 2>&1; then
    echo "Error: ${REPRO_JSON} is not valid JSON" >&2
    exit 1
fi
if [ ! -s "$PATCH_FILE" ]; then
    echo "Error: ${PATCH_FILE} is missing or empty" >&2
    exit 1
fi

# Deterministic backstop, independent of whatever the proposing skill's own
# capture instructions say: a nightly-failure fix has no legitimate reason
# to touch this pipeline's own `.claude/` tooling or `AGENTS.md`. Both are
# only present in this checkout because of the rocm-dev-infra overlay
# claude_issue_triage.yml restores over it, never because of the fix itself
# - confirmed in production (ROCm/xla#1720), where an overly broad patch
# capture picked up `.claude/skills` (a symlink on `main`, replaced by a
# real directory from the overlay) and `AGENTS.md` as unrelated deletions.
if grep -qE '^diff --git a/(AGENTS\.md|\.claude/)' "$PATCH_FILE"; then
    echo "Error: ${PATCH_FILE} touches AGENTS.md or .claude/ - out of scope for a nightly-failure fix" >&2
    echo "patch_out_of_scope" > "$OUTCOME_OUT"
    exit 0
fi

KIND=$(jq -r '.kind' "$REPRO_JSON")
COMMAND=$(jq -r '.command' "$REPRO_JSON")
TARGET=$(jq -r '.target' "$REPRO_JSON")
mapfile -t FLAGS < <(jq -r '.flags[]' "$REPRO_JSON")

if [ "$KIND" != "test" ] && [ "$KIND" != "build" ]; then
    echo "Error: unexpected kind '${KIND}' in ${REPRO_JSON} (must be 'test' or 'build')" >&2
    exit 1
fi

# Same rocm_rbe EngFlow host-override rule rocm-build-safety documents for
# an agent to apply by hand - reimplemented here verbatim, since no agent
# reads that skill in this job.
RBE_OVERRIDE=()
if printf '%s\n' "${FLAGS[@]}" | grep -qx -- '--config=rocm_rbe'; then
    RBE_OVERRIDE=(
        --remote_cache=grpcs://actinolite.cluster.engflow.com
        --remote_executor=grpcs://actinolite.cluster.engflow.com
        --bes_backend=grpcs://actinolite.cluster.engflow.com
        --bes_results_url=https://actinolite.cluster.engflow.com/invocation/
    )
fi

# Heavy repetition rules out RBE worker/cache flakiness for a test - same
# volume respond-to-mention's own Steps 2-4 already used. Meaningless for a
# plain build (nothing to repeat), so left empty for kind=build.
REPEAT_FLAGS=()
if [ "$KIND" = "test" ]; then
    REPEAT_FLAGS=(--runs_per_test=20 --test_arg=--gtest_repeat=50 --nocache_test_results)
fi

# "bazel" alone has no subcommand - unlike run_xla_ci_build.sh, which adds
# its own "test"/"build" internally - so a bare `command: "bazel"` needs
# $KIND spliced in right after it, or bazel rejects the whole invocation as
# a usage error (exit 2), which run_once below would otherwise misread as
# a genuine red.
BAZEL_SUBCOMMAND=()
if [ "$COMMAND" = "bazel" ]; then
    BAZEL_SUBCOMMAND=("$KIND")
fi

echo "Validating proposed fix: ${COMMAND} ... -- ${TARGET} (kind=${KIND})" >&2

# Only a real target failure counts as "red" - exit 3 for a test, exit 1
# for a build (see `bazel help exit-codes`). Every other exit code (RBE
# unavailable/timed out, OOM, a killed worker, docker exec itself failing,
# a bazel usage error, ...) is an infrastructure problem, not a verdict on
# the fix, and must not be read as "red"/"green" in either direction -
# misreading one as green in Phase 3 (the revert-and-expect-red check)
# would falsely "verify" a fix and open a PR on the strength of an
# unrelated outage.
EXPECTED_FAILURE_CODE=3
if [ "$KIND" = "build" ]; then
    EXPECTED_FAILURE_CODE=1
fi

# Exit status: 0 = green, $EXPECTED_FAILURE_CODE (or $1, if the caller
# passed one - see Phase 2 below) = genuine red, anything else =
# infrastructure problem (caller should fail the job, not record a
# validation outcome).
#
# $1 (optional): an extra exit code to also treat as red, on top of
# $EXPECTED_FAILURE_CODE. Only Phase 2 passes one (1, unconditionally) -
# `bazel test` itself exits 1 for a compile/analysis error rather than 3,
# so for kind=test this is otherwise indistinguishable from a genuine
# infrastructure problem, and a fix that doesn't even compile is exactly
# "fix_insufficient", not an infra failure. Phases 1 and 3 deliberately
# don't pass this - there, exit 1 would mean the *original* checkout (sans
# fix, or with the fix reverted) fails to build, which contradicts the
# nightly run that produced this issue in the first place, so it's still
# treated as an infra problem worth a hard failure rather than a result.
run_once() {
    local extra_red_code="${1:-}"
    docker exec rocmless-debug "$COMMAND" "${BAZEL_SUBCOMMAND[@]}" "${FLAGS[@]}" "${RBE_OVERRIDE[@]}" \
        --strategy=TestRunner=remote,local "${REPEAT_FLAGS[@]}" -- "$TARGET"
    local status=$?
    if [ "$status" -eq 0 ]; then
        return 0
    elif [ "$status" -eq "$EXPECTED_FAILURE_CODE" ]; then
        return 1
    elif [ -n "$extra_red_code" ] && [ "$status" -eq "$extra_red_code" ]; then
        return 1
    else
        echo "Error: ${COMMAND} exited ${status} (expected 0 or ${EXPECTED_FAILURE_CODE}) - infrastructure problem, not a verdict on the fix" >&2
        exit 1
    fi
}

write_outcome() {
    echo "$1" > "$OUTCOME_OUT"
    echo "Outcome: $1" >&2
}

echo "--- Phase 1: baseline (fix not applied) ---" >&2
if run_once; then
    write_outcome "never_reproduced"
    exit 0
fi

echo "--- Phase 2: apply fix, expect green ---" >&2
if ! git apply --check "$PATCH_FILE" 2>/dev/null; then
    write_outcome "patch_apply_failed"
    exit 0
fi
git apply "$PATCH_FILE"

if ! run_once 1; then
    git apply -R "$PATCH_FILE"
    write_outcome "fix_insufficient"
    exit 0
fi

echo "--- Phase 3: revert fix, confirm causality ---" >&2
git apply -R "$PATCH_FILE"

if run_once; then
    # Stayed green even reverted - tree is already clean, leave it that way.
    write_outcome "not_caused_by_fix"
    exit 0
fi

# Red again with the fix reverted: causality confirmed. Re-apply so the
# working tree ends with the fix in place (nothing committed from here).
git apply "$PATCH_FILE"
write_outcome "verified"
