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
# Deterministic replacement for asking an agent to verify a proposed fix -
# called via the shared `claude_validate_fix.yml` reusable workflow by both
# the fully-automatic pipeline (rocm_infra_monitor.yml's validate_solution,
# for analyze-and-propose-fix's own candidates) and a human's own
# `@claude verify this` (rocm_infra_agent.yml's validate_mention_fix, for
# respond-to-mention's candidates). A custom investigation that doesn't
# reduce to one fixed repro command - a different approach, a breakpoint,
# anything respond-to-mention's own judgment decides instead of validating
# an existing proposal - still goes through that skill directly, not this
# script. Once a candidate fix exists as a plain diff plus a structured
# description of the exact command that originally failed, applying it and
# reading bazel's own exit code is entirely mechanical - no model judgment
# needed to run the same reproduce -> apply -> revert cycle either skill
# used to do by hand.
#
# Must run on the `build-only-xla` host with the rocmless container already
# started under container_name (same precondition claude_validate_fix.yml's
# own container-invoking steps have) - every bazel/run_xla_ci_build.sh
# invocation is wrapped in `docker exec <container_name> ...` per the
# rocm-build-safety skill's rules, reimplemented here in bash since no agent
# is present to read that skill. container_name must be unique to this
# run/entry, never a fixed literal like "rocmless-debug" - build-only-xla
# is a persistent, shared runner, and a fixed name would let one job's own
# startup cleanup kill another job's still-running container mid-build,
# confirmed as a real risk in review (ROCm/xla#1720).
#
# Usage: validate_proposed_fix.sh <repro_command_json> <patch_file> <outcome_out_file> <container_name>
#
# Args:
#   repro_command_json: the claude_repro_command.json analyze-and-propose-fix
#     or respond-to-mention wrote (same shape either way) -
#     {"kind": "test|build", "command": "...", "target": "...",
#     "flags": [...]}. flags must NOT already include
#     --strategy=TestRunner=remote,local or the rocm_rbe host-override
#     flags - this script adds those itself, unconditionally. If command is
#     the bare "bazel" (as opposed to run_xla_ci_build.sh, which adds its
#     own subcommand), this script also splices in "$kind" ("test" or
#     "build") as bazel's subcommand itself.
#   patch_file: the claude_fix.patch to validate - a plain `git diff`
#     against the exact commit already checked out in the current working
#     directory.
#   outcome_out_file: where to write exactly one of the six literal
#     outcome strings below.
#   container_name: the exact name claude_validate_fix.yml started the
#     rocmless sidecar container under for this run/entry.
#
# Output (outcome_out_file, exactly one line, one of the six):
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
#   0: one of the six outcomes above was reached and written (a "clean"
#      conclusion either way, not necessarily a passing fix)
#   1: a genuine infrastructure problem unrelated to the fix itself
#      (bad arguments, container unreachable, malformed JSON, etc.) - the
#      caller should treat this as a real job failure, not a validation
#      outcome.

set -uo pipefail

if [ $# -ne 4 ]; then
    echo "Usage: $0 <repro_command_json> <patch_file> <outcome_out_file> <container_name>" >&2
    exit 1
fi

REPRO_JSON="$1"
PATCH_FILE="$2"
OUTCOME_OUT="$3"
CONTAINER_NAME="$4"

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
# Matches both a git-format hunk header (`diff --git a/...`) and the plain
# `--- a/...` header capture_fix_patch.sh's own overlay-edit/deletion
# hunks use (they have no shared history to produce a git-format diff
# against) - a patch built only from those would otherwise slip past a
# check that only looked for the git-format line.
if grep -qE '^(diff --git a/|--- a/)(AGENTS\.md|\.claude/)' "$PATCH_FILE"; then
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

# Heavy repetition rules out RBE worker/cache flakiness for a test.
# --runs_per_test alone (bazel-level: each repeat is its own sandbox, with
# its own --test_timeout) rather than also stacking
# --test_arg=--gtest_repeat=<n> in-process: the latter only works for a
# gtest binary and silently breaks anything else (a py/absl test rejects
# the unknown flag outright, a lit test ignores it) - both read as a
# genuine "fix_insufficient" rather than the flag-compatibility problem
# they actually are - and even for a real gtest target, 50 in-process
# repeats inside one sandbox's timeout risks a spurious timeout read as
# red. Meaningless for a plain build (nothing to repeat), so left empty
# for kind=build.
REPEAT_FLAGS=()
if [ "$KIND" = "test" ]; then
    REPEAT_FLAGS=(--runs_per_test=20 --nocache_test_results)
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

# Only a real target failure counts as "red" - every other exit code (RBE
# unavailable/timed out, OOM, a killed worker, docker exec itself failing,
# a bazel usage error, ...) is an infrastructure problem, not a verdict on
# the fix, and must not be read as "red"/"green" in either direction -
# misreading one as green in Phase 3 (the revert-and-expect-red check)
# would falsely "verify" a fix and open a PR on the strength of an
# unrelated outage.
#
# Which exit codes are "red" depends on whether a *test* phase actually
# runs, which is not the same question as `kind`: `kind` only records what
# originally failed, but run_xla_ci_build.sh always invokes `bazel test`
# internally regardless of `kind` (it has no build-only mode), so a
# `kind=build` failure reported through that command can still only
# manifest as one of bazel's test-command exit codes. Bazel's own exit
# codes (see `bazel help exit-codes`): 1 = build/analysis failed (the only
# possible red code for a build-only invocation - no test phase exists to
# produce anything else), 3 = tests failed (only possible once a test
# phase actually ran). So: a test phase runs whenever the command is
# run_xla_ci_build.sh (always, any `kind`) or bare "bazel" with
# `kind=test` (test is spliced in as its own subcommand - see
# BAZEL_SUBCOMMAND above) - in both cases 1 and 3 are equally valid red
# outcomes in *every* phase, including the baseline: a `kind=build`
# nightly failure's own unpatched baseline genuinely exits 1, and that is
# the original failure, not a contradiction of it. Only a bare "bazel"
# invocation with `kind=build` (no test phase ever runs) is restricted to
# exit 1 alone.
if [ "$COMMAND" = "build_tools/rocm/run_xla_ci_build.sh" ] || { [ "$COMMAND" = "bazel" ] && [ "$KIND" = "test" ]; }; then
    RED_CODES=(1 3)
else
    RED_CODES=(1)
fi

# Exit status: 0 = green, any code in $RED_CODES = genuine red, anything
# else = infrastructure problem (caller should fail the job, not record a
# validation outcome).
run_once() {
    docker exec "$CONTAINER_NAME" "$COMMAND" "${BAZEL_SUBCOMMAND[@]}" "${FLAGS[@]}" "${RBE_OVERRIDE[@]}" \
        --strategy=TestRunner=remote,local "${REPEAT_FLAGS[@]}" -- "$TARGET"
    local status=$?
    if [ "$status" -eq 0 ]; then
        return 0
    fi
    local code
    for code in "${RED_CODES[@]}"; do
        if [ "$status" -eq "$code" ]; then
            return 1
        fi
    done
    echo "Error: ${COMMAND} exited ${status} (expected 0 or one of: ${RED_CODES[*]}) - infrastructure problem, not a verdict on the fix" >&2
    exit 1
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

if ! run_once; then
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
