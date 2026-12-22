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
# Check the one new comment an `issue_comment: created` event told us about
# - on ANY issue in CI_REPO, not just the per-failure issues the nightly
# monitor creates - and queue it if it starts with `@claude <instructions>`
# and qualifies. Authorization (who is allowed to trigger this at all) is
# the caller's job, not this script's: see rocm_infra_agent.yml's
# author_association check in the workflow `if:`.
#
# Usage:
#   collect_claude_mention_targets.sh <issue_number> <comment_id> \
#       <comment_body> <commenter_login>
#
# A comment qualifies if, and only if:
#   - its body starts with `@claude` (case-insensitive), AND
#   - no comment already on the issue contains the matching mention marker
#     for this exact instruction text (see below) - once a given
#     instruction has been attempted, it is never repeated, but a new
#     comment with different text after `@claude` queues a fresh run,
#     since that's a new, distinct ask.
#
# Each qualifying comment is classified by the issue it's on:
#   - "priority": the issue carries `rocm-infra-error` or `rbe-node-health`
#     and the instructions start with "priority", "prioritize",
#     "reprioritize" or "deprioritize" (any case, -ise too). Checked first,
#     so a priority request never reaches the code-changing skills. Handled
#     by handle-priority-request; mention marker:
#     `<!-- claude-priority-mention:INSTRUCTIONS_HASH -->`.
#   - "ci_failure": the issue carries the `rocm-infra-error` label, its
#     body carries a `<!-- rocm-nightly-failure:SIGNATURE -->` marker
#     (never the title - see collect_claude_debug_targets.sh for why: the
#     title is free-form and analyze-and-propose-fix rewrites it once it has
#     a root cause), and a `- Failing job: <url>` line is present too -
#     i.e. it's one of the nightly monitor's own per-failure issues. These
#     get the full treatment: a specific commit to check out, a job/step
#     signature, and the respond-to-mention skill's reproduce/apply/revert
#     protocol. Mention marker: `<!-- rocm-nightly-claude-mention:JOB_NAME /
#     STEP_NAME:INSTRUCTIONS_HASH -->`.
#   - "general": anything else - an ordinary issue with no CI-failure
#     context to reproduce. These get the lighter respond-to-issue skill:
#     no checkout of a specific commit, no build/test, just the repo's own
#     default branch to read code from and a comment in reply. Mention
#     marker: `<!-- claude-mention:INSTRUCTIONS_HASH -->` (no job/step to
#     fold in, since the marker only needs to be unique within this one
#     issue's own comments). A "general" target posted on an existing PR
#     (rather than a plain issue) whose head branch already lives in
#     CI_REPO gets a variant of this: repository/head_sha/base_branch point
#     at the PR's own branch/tip instead of "main", and two extra fields -
#     is_pr_followup: "true" and pr_branch_name: <the PR's branch> - are
#     set so respond-to-issue knows to skip its own main-vs-rocm-dev-infra
#     base-branch decision and just continue that PR's branch. A
#     cross-repository PR (head lives in a fork) falls back to the plain
#     "main"-based general target instead - out of scope, same as any
#     other skip case here.
#
# Output:
#   A single compact JSON array on stdout (diagnostics on stderr). Each
#   element has `type: "priority"` and {issue_number, comment_id,
#   commenter_login, instructions, instructions_hash}, or
#   `type: "ci_failure"` and {issue_number, comment_id,
#   commenter_login, job_name, step_name, repository, head_sha, failure_url,
#   run_id, job_id, instructions, instructions_hash, base_branch}, or
#   `type: "general"` and {issue_number, comment_id, commenter_login,
#   repository, head_sha, instructions, instructions_hash, base_branch,
#   is_pr_followup, pr_branch_name}. base_branch is always the literal
#   "main": for a ci_failure target because nightly CI only ever tests
#   main-mirrored code, and for a general target as just the conservative
#   default - respond-to-issue decides the real target itself (main, or
#   ROCm/xla's own disjoint rocm-dev-infra branch, if the request turns out
#   to be about this pipeline's own files) and overrides this by writing
#   claude_result.json's own "pr_base" field, which claude_apply_patch.yml prefers over this
#   field when present - see respond-to-issue/SKILL.md. The one exception is
#   a general target whose comment was posted on an existing, same-repo PR:
#   base_branch (and head_sha/repository) are set to that PR's own
#   branch/tip instead, is_pr_followup is "true", and pr_branch_name
#   restates the branch name for the workflow prompt - respond-to-issue
#   must NOT write a pr_base override for one of these (see its own
#   SKILL.md). repository/head_sha are likewise fixed at "ROCm/xla"/"main"
#   for an ordinary general target - there's
#   no failing job to derive them from, "main" is just the checkout ref
#   claude_issue_triage.yml starts respond-to-issue's working tree from.
#   All three fields are included (even for "general", with no distinct
#   commit to check out) only so a patch this target's skill run produces
#   can still be applied/PR'd the same way claude_apply_patch.yml does for
#   a "ci_failure" target. commenter_login is the GitHub login of whoever
#   posted the `@claude` comment - threaded all the way to
#   claude_apply_patch.yml, which attributes the resulting commit to them
#   (instead of the usual github-actions[bot] identity) and includes an
#   upstream-PR compare link in its own completion comment.
#   "[]" if there is nothing to act on.
#
# Exit codes:
#   0: Success
#   1: Error

set -euo pipefail

# Repository hosting the monitored runs and the per-failure issues.
CI_REPO="ROCm/xla"
LABEL="rocm-infra-error"
NODE_HEALTH_LABEL="rbe-node-health"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Checks one comment against every qualifying rule above and, if it
# qualifies, prints its JSON target object on stdout (nothing otherwise).
# ISSUE_BODY/ISSUE_HAS_LABEL describe the issue itself (the
# signature and "Failing job:" line, if any, live in the body, not in any
# comment, and never in the title - see the classification comment below).
# ALL_COMMENTS_TEXT is every existing comment's body on the issue,
# newline-joined, searched only for the mention-marker dedup check below.
# PR_BRANCH_NAME/PR_HEAD_SHA are only non-empty when ISSUE_NUMBER is
# actually a PR whose head branch already lives in CI_REPO (resolved once,
# below, before this is called) - empty for a plain issue or a
# cross-repository PR, in which case this falls back to the plain
# "main"-based general target exactly as before.
process_comment() {
    local ISSUE_NUMBER="$1" COMMENT_ID="$2" COMMENT_BODY="$3" ISSUE_BODY="$4" ISSUE_HAS_LABEL="$5" ALL_COMMENTS_TEXT="$6" COMMENTER_LOGIN="$7" PR_BRANCH_NAME="$8" PR_HEAD_SHA="$9" ISSUE_IS_INFRA="${10}"

    echo "Checking comment ${COMMENT_ID} on issue #${ISSUE_NUMBER}" >&2

    # Classify: does this look like one of the nightly monitor's own
    # per-failure issues (label + a `rocm-nightly-failure:` signature
    # marker in the body + a parseable "Failing job:" line), or an
    # ordinary issue? Only an issue satisfying all three gets the
    # "ci_failure" treatment - any one of them missing (a human-created
    # issue that merely reuses the label) falls back to "general" rather
    # than half-applying the CI-failure protocol to something it doesn't
    # actually describe. Deliberately NOT based on the title - that's
    # free-form (analyze-and-propose-fix rewrites it to something more
    # descriptive once it has a root cause), so the signature is always
    # recovered from the body marker instead, same as
    # collect_claude_debug_targets.sh.
    local IS_CI_FAILURE=false SIGNATURE="" FAILURE_URL=""
    if [ "$ISSUE_HAS_LABEL" = "true" ]; then
        SIGNATURE=$(printf '%s' "$ISSUE_BODY" | grep -oP '(?<=<!-- rocm-nightly-failure:)[^>]*(?= -->)' | head -1 || true)
        if [ -n "$SIGNATURE" ]; then
            FAILURE_URL=$(printf '%s' "$ISSUE_BODY" | grep -oP '(?<=- Failing job: )\S+' | head -1 || true)
            if [ -n "$FAILURE_URL" ]; then
                IS_CI_FAILURE=true
            fi
        fi
    fi

    # The whole comment *is* the instruction now (it's a brand-new comment,
    # not a line edited into a larger existing one) - just strip the
    # leading `@claude` token and any immediately-following punctuation/
    # whitespace, keeping every line after that.
    if ! printf '%s' "$COMMENT_BODY" | grep -qP '^[[:space:]]*@[Cc][Ll][Aa][Uu][Dd][Ee]([^a-zA-Z]|$)'; then
        echo "  -> comment does not start with @claude, skipping" >&2
        return
    fi
    local INSTRUCTIONS
    INSTRUCTIONS=$(printf '%s' "$COMMENT_BODY" \
        | sed -E '1s/^[[:space:]]*@[Cc][Ll][Aa][Uu][Dd][Ee][[:space:]:,]*//' \
        | sed -E 's/^[[:space:]]+|[[:space:]]+$//g')
    if [ -z "$INSTRUCTIONS" ]; then
        echo "  -> no instructions after @claude, skipping" >&2
        return
    fi

    local INSTRUCTIONS_HASH MENTION_MARKER
    INSTRUCTIONS_HASH=$(printf '%s' "$INSTRUCTIONS" | sha256sum | cut -c1-12)

    if [ "$ISSUE_IS_INFRA" = "true" ] \
        && printf '%s' "$INSTRUCTIONS" | head -n1 | grep -qiP '^((re|de)-?)?prioriti[sz]e\b|^priority\b'; then
        if printf '%s' "$ALL_COMMENTS_TEXT" | grep -qF "<!-- claude-priority-mention:${INSTRUCTIONS_HASH} -->"; then
            echo "  -> this exact priority request was already handled, skipping" >&2
            return
        fi
        echo "  -> queued (priority): ${INSTRUCTIONS}" >&2
        jq -nc \
            --arg issue_number "$ISSUE_NUMBER" \
            --arg comment_id "$COMMENT_ID" \
            --arg commenter_login "$COMMENTER_LOGIN" \
            --arg instructions "$INSTRUCTIONS" \
            --arg instructions_hash "$INSTRUCTIONS_HASH" \
            '{type: "priority", issue_number: $issue_number, comment_id: $comment_id,
              commenter_login: $commenter_login,
              instructions: $instructions, instructions_hash: $instructions_hash}'
        return
    fi
    if [ "$IS_CI_FAILURE" = true ]; then
        MENTION_MARKER="<!-- rocm-nightly-claude-mention:${SIGNATURE}:${INSTRUCTIONS_HASH} -->"
    else
        MENTION_MARKER="<!-- claude-mention:${INSTRUCTIONS_HASH} -->"
    fi
    if printf '%s' "$ALL_COMMENTS_TEXT" | grep -qF "$MENTION_MARKER"; then
        echo "  -> this exact instruction was already acted on, skipping" >&2
        return
    fi

    if [ "$IS_CI_FAILURE" != true ]; then
        # repository/head_sha are fixed, not derived from any failing job -
        # there isn't one here; head_sha is just the checkout ref
        # claude_issue_triage.yml starts from ("main" - respond-to-issue's
        # own working tree additionally gets rocm-dev-infra's unique
        # pipeline paths overlaid in, so it can edit either kind of file
        # regardless). base_branch is likewise just the conservative
        # default - respond-to-issue decides the real target itself (it
        # knows exactly which file(s) it changed) and, if that's
        # rocm-dev-infra instead, overrides this by writing
        # claude_result.json's own "pr_base" field, which claude_apply_patch.yml prefers
        # when present. Both fields are included (even with no distinct
        # commit to check out) only so a patch this target's skill run
        # might produce can still be applied/PR'd the same way
        # claude_apply_patch.yml does for a "ci_failure" target.
        #
        # Unless this comment was actually posted on an existing, same-repo
        # PR (PR_BRANCH_NAME/PR_HEAD_SHA non-empty, resolved by the caller
        # below) - then repository/head_sha/base_branch point at that PR's
        # own branch/tip instead, so respond-to-issue's working tree starts
        # from the PR's own branch and claude_apply_patch.yml bases the new
        # PR on it (continuing that PR's work) rather than on "main".
        # is_pr_followup/pr_branch_name tell the workflow prompt and the
        # skill to skip the usual main-vs-rocm-dev-infra decision entirely
        # for this one - see rocm_infra_agent.yml and respond-to-issue's
        # own SKILL.md.
        local HEAD_SHA="main" BASE_BRANCH="main" IS_PR_FOLLOWUP="false"
        if [ -n "$PR_BRANCH_NAME" ]; then
            HEAD_SHA="$PR_HEAD_SHA"
            BASE_BRANCH="$PR_BRANCH_NAME"
            IS_PR_FOLLOWUP="true"
            echo "  -> queued (general, PR follow-up on branch ${PR_BRANCH_NAME}): ${INSTRUCTIONS}" >&2
        else
            echo "  -> queued (general): ${INSTRUCTIONS}" >&2
        fi
        jq -nc \
            --arg issue_number "$ISSUE_NUMBER" \
            --arg comment_id "$COMMENT_ID" \
            --arg commenter_login "$COMMENTER_LOGIN" \
            --arg repository "$CI_REPO" \
            --arg head_sha "$HEAD_SHA" \
            --arg base_branch "$BASE_BRANCH" \
            --arg instructions "$INSTRUCTIONS" \
            --arg instructions_hash "$INSTRUCTIONS_HASH" \
            --arg is_pr_followup "$IS_PR_FOLLOWUP" \
            --arg pr_branch_name "$PR_BRANCH_NAME" \
            '{type: "general", issue_number: $issue_number, comment_id: $comment_id,
              commenter_login: $commenter_login,
              repository: $repository, head_sha: $head_sha, base_branch: $base_branch,
              instructions: $instructions, instructions_hash: $instructions_hash,
              is_pr_followup: $is_pr_followup, pr_branch_name: $pr_branch_name}'
        return
    fi

    # Split at the LAST " / ", not the first: JOB_NAME itself routinely
    # contains " / " (reusable-workflow-called jobs are named
    # "caller / callee", e.g. "jax-upstream / JAX Upstream Linux x86 ..."),
    # while STEP_NAME never does.
    local JOB_NAME="${SIGNATURE% / *}" STEP_NAME="${SIGNATURE##* / }"

    # .../actions/runs/<run_id>/job/<job_id>
    local JOB_ID RUN_ID
    JOB_ID=$(printf '%s' "$FAILURE_URL" | grep -oP '(?<=/job/)[0-9]+' | head -1 || true)
    RUN_ID=$(printf '%s' "$FAILURE_URL" | grep -oP '(?<=/runs/)[0-9]+' | head -1 || true)
    if [ -z "$JOB_ID" ]; then
        echo "  -> could not parse a job ID out of ${FAILURE_URL}, skipping" >&2
        return
    fi

    # The job's log may have aged out of GitHub's retention window by the
    # time someone adds `@claude` - don't fail the run over an expired
    # log, just skip this comment with a diagnostic. A command used
    # directly as an `if` condition is exempt from `set -e`, so this
    # doesn't need any extra guarding.
    local HEAD_REPOSITORY HEAD_SHA CHECKOUT_INFO
    if CHECKOUT_INFO=$("${SCRIPT_DIR}/get_checkout_source.sh" "$CI_REPO" "$JOB_ID" 2>/dev/null); then
        HEAD_REPOSITORY=$(printf '%s\n' "$CHECKOUT_INFO" | sed -n '1p')
        HEAD_SHA=$(printf '%s\n' "$CHECKOUT_INFO" | sed -n '2p')
    else
        echo "  -> could not resolve the original checkout (log likely expired)" >&2
        return
    fi

    echo "  -> queued (ci_failure): ${INSTRUCTIONS}" >&2
    jq -nc \
        --arg issue_number "$ISSUE_NUMBER" \
        --arg comment_id "$COMMENT_ID" \
        --arg commenter_login "$COMMENTER_LOGIN" \
        --arg job_name "$JOB_NAME" \
        --arg step_name "$STEP_NAME" \
        --arg repository "$HEAD_REPOSITORY" \
        --arg head_sha "$HEAD_SHA" \
        --arg failure_url "$FAILURE_URL" \
        --arg run_id "$RUN_ID" \
        --arg job_id "$JOB_ID" \
        --arg instructions "$INSTRUCTIONS" \
        --arg instructions_hash "$INSTRUCTIONS_HASH" \
        '{type: "ci_failure", issue_number: $issue_number, comment_id: $comment_id,
          commenter_login: $commenter_login,
          job_name: $job_name, step_name: $step_name, repository: $repository,
          head_sha: $head_sha, failure_url: $failure_url, run_id: $run_id,
          job_id: $job_id, instructions: $instructions,
          instructions_hash: $instructions_hash, base_branch: "main"}'
}

TARGETS="[]"

if [ $# -ne 4 ]; then
    echo "Usage: $0 <issue_number> <comment_id> <comment_body> <commenter_login>" >&2
    exit 1
fi
ISSUE_NUMBER="$1"
COMMENT_ID="$2"
COMMENT_BODY="$3"
COMMENTER_LOGIN="$4"

ISSUE_JSON=$(gh issue view "$ISSUE_NUMBER" --repo "$CI_REPO" --json body,labels)
ISSUE_BODY=$(printf '%s' "$ISSUE_JSON" | jq -r '.body')
ISSUE_HAS_LABEL=$(printf '%s' "$ISSUE_JSON" | jq --arg l "$LABEL" '[.labels[].name] | any(. == $l)')
ISSUE_IS_INFRA=$(printf '%s' "$ISSUE_JSON" | jq --arg a "$LABEL" --arg b "$NODE_HEALTH_LABEL" \
    '[.labels[].name] | any(. == $a or . == $b)')
ALL_COMMENTS_TEXT=$(gh api --paginate "/repos/${CI_REPO}/issues/${ISSUE_NUMBER}/comments" | jq -r '[.[].body] | join("\n")')

# Is ISSUE_NUMBER actually a PR? (issue_comment fires for PR comments too -
# GitHub represents a PR as an issue for this API, with a non-null
# `pull_request` field.) Only resolved as a PR follow-up target if its head
# branch already lives in CI_REPO - a cross-repository PR (head in a fork)
# falls back to the plain "main"-based general target instead, same as any
# other out-of-scope case here (see the header comment above).
PR_BRANCH_NAME="" PR_HEAD_SHA=""
IS_PR=$(gh api "repos/${CI_REPO}/issues/${ISSUE_NUMBER}" --jq '.pull_request != null')
if [ "$IS_PR" = "true" ]; then
    PR_JSON=$(gh pr view "$ISSUE_NUMBER" --repo "$CI_REPO" --json headRefName,headRefOid,isCrossRepository)
    if [ "$(printf '%s' "$PR_JSON" | jq -r '.isCrossRepository')" = "true" ]; then
        echo "#${ISSUE_NUMBER} is a cross-repository PR (head in a fork) - treating as a plain general target" >&2
    else
        PR_BRANCH_NAME=$(printf '%s' "$PR_JSON" | jq -r '.headRefName')
        PR_HEAD_SHA=$(printf '%s' "$PR_JSON" | jq -r '.headRefOid')
    fi
fi

TARGET=$(process_comment "$ISSUE_NUMBER" "$COMMENT_ID" "$COMMENT_BODY" "$ISSUE_BODY" "$ISSUE_HAS_LABEL" "$ALL_COMMENTS_TEXT" "$COMMENTER_LOGIN" "$PR_BRANCH_NAME" "$PR_HEAD_SHA" "$ISSUE_IS_INFRA")
if [ -n "$TARGET" ]; then
    TARGETS=$(printf '%s' "$TARGETS" | jq -c --argjson t "$TARGET" '. + [$t]')
fi

printf '%s\n' "$TARGETS"
