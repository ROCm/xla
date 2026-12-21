---
name: fix-issue
description: Take an XLA bug from report to PR - turn an issue, CI job, failing test or bug description into a problem statement, check it isn't already fixed, reproduce it on RBE from the last nightly's commit (warm cache), find the root cause, fix it with a regression test, prove the fix red -> green, and open the PR with create-pr. Works interactively or fully autonomously. Use when asked to fix, resolve or work on an issue, a bug, a failing or flaky test, a crash, or a perf regression in XLA.
argument-hint: "<issue URL|#number|CI job URL|test target|description> [--base <ref>] [--no-pr]"
---

# Fix an XLA issue

Runs the whole loop by handing each step to the skill that owns it. Read
`bazel-hygiene` before the first bazel command; it applies to every step.

## Running with or without a human

The caller may be a developer or an autonomous agent; never assume someone
will answer. At every decision below:

- If a human is in the conversation, ask when the choice changes the outcome
  (several fixes with different trade-offs, a change outside the issue's
  scope, deleting someone's work).
- Otherwise pick the option this skill marks as the default, write the
  assumption down, and keep going. Every assumption goes into the report.
- Outward actions (push, PR, issue or PR comments) happen only when the
  invocation asked for them or a human confirms. Otherwise stop with the
  branch ready and print the command that would do it.

## 1. Problem statement

Normalize the input into: symptom (error text, wrong value, crash, hang,
slowdown), target and test case, bazel config, GPU (gfx), first commit known
bad, last known good if any.

- Issue: `gh api repos/<repo>/issues/<n>` and `.../issues/<n>/comments`
  (`gh issue view` fails on some repos on the Projects (classic)
  deprecation). A 404 on a private repo: if `gh auth status` lists another
  account, prefix each command with `GH_TOKEN=$(gh auth token --user <it>)`;
  don't switch the active account. Read the body and every comment. If a
  comment already has an analysis or a proposed fix, start from it instead of
  re-deriving it, but verify it.
- CI job URL: get the log (`gh api --allow-escape-sequences
  repos/<repo>/actions/jobs/<id>/logs`), the exact command, the failing
  target, and the commit it built (`build_tools/rocm/get_checkout_source.sh
  <repo> <job id>`).
- Test target or free text: take what is given; fill the rest from the code.

Classify it: **bug** (a symptom to reproduce: steps 4-7 as written),
**no-behavior-change** (cleanup, dead code, refactor: skip step 4 and the
regression test; step 7 proof is the build plus the affected tests green),
or **perf** (steps 4 and 7 through `run-hlo-perf-rbe`).

If the input is too vague to name a symptom or a change, ask; without a
human, report what is missing and stop.

## 2. Already fixed or in flight?

Cheap, so before any build:

- `git fetch upstream`, then `git log --oneline <bad commit>..upstream/main --
  <implicated files>`; read any commit that mentions the test, symptom or
  function.
- `gh search prs --repo openxla/xla --state open "<file or symbol>"`; and the
  same on `ROCm/xla`. Read the diff only of the one or two that touch the
  failing code.

A merged fix: report it (SHA, subject) and stop, after reproducing green at
it if cheap. An open PR: note it, and continue only if asked to or it
doesn't cover this failure. For an issue with several items, decide per
item: skip one an open PR already covers and name the PR in the report.

## 3. Workspace

- Base: the XLA commit of the last ROCm nightly, whatever its result. Its
  outputs are in the RBE cache, so the first build is mostly cache hits.
  Find it:

  ```bash
  t=$(gh run list --repo ROCm/xla --workflow rocm_xla_ci_nightly.yml \
        --limit 1 --json createdAt --jq '.[0].createdAt')
  git fetch upstream main && git rev-list -1 --before="$t" upstream/main
  ```

  The nightly checks out `openxla/xla@main` a minute or two after it starts,
  so this is almost always its commit, and a near miss still hits the cache.
  The exact one is in a job's log: `build_tools/rocm/get_checkout_source.sh
  ROCm/xla <execute-xla-ut-nightly job id>` (needs a `gh` with
  `--allow-escape-sequences`). Use
  `--base` or the issue's failing commit instead when the bug is only at a
  newer commit. If that commit fails in repo fetch or patching, step back per
  `bazel-hygiene` section 4.
- Branch `<username>/<feature>`, `<username>` as defined in `create-pr`
  step 2; `<feature>` a short dash-separated name of the bug. Reuse follows
  `bazel-hygiene` section 1 (another session's worktree only with an OK);
  otherwise:
  `git worktree add -b <username>/<feature> worktrees/<feature> <base>`.

## 4. Reproduce (red)

- Run the one failing target with `run-xla-tests` on RBE, narrowed with
  `--test_filter` to the failing case, with the config from step 1.
- Backend: Buildbarn, `--config=rocm_rbe_internal`. Bases older than
  `b33e7403ae` (2026-12-08) don't define it: use `rocm_rbe_dev` with the TLS
  override in `bazel-hygiene` section 4. Multi-GPU tests on Buildbarn: add
  `--repo_env=TF_ROCM_RBE_MULTI_GPU_POOL=linux_x64_multigpu_4` (pools
  `linux_x64_multigpu_{2,4,8}`; `run_test.sh` defaults to
  `linux_x64_multi4`, which doesn't exist and fails with "No workers
  exist"). If they still can't run, leave them to PR CI and list them as not
  run.
- Flaky symptom: `--runs_per_test=N --nocache_test_results` with N sized so
  the run takes minutes, not hours. Record the failure rate.
- Perf regression: measure with `run-hlo-perf-rbe` on the affected models.
- Not reproducible at the base: try the issue's own commit. Still green:
  report that, with what was run, and stop.
- Red at the base, a known good commit, and no obvious cause from reading
  the failure: find the culprit with `bisect-xla` first.

## 5. Root cause

Read the failure, the test, and the code it exercises. For crashes and hangs,
use the techniques in `gpu-debugging` (reading crash output from the test
log, the ROCR Debug Agent for hangs, VLOG modules, hsaco disassembly -
rocgdb/gdb attach is prohibited there, since it has caused the GPU driver on
RBE nodes to hang permanently and unkillably). Look first at ROCm/CUDA divergence:
`IsCuda()` gates, warp size 64, gfx predicates, a CUDA-only path with no ROCm
counterpart.

Write the cause down in one or two sentences, with file:line, before editing.
If the fix is more than a local change, or there are several reasonable
fixes: ask; without a human, take the smallest one that fixes the cause (not
the symptom) and say why.

## 6. Fix

- Smallest change that fixes the cause; nothing unrelated. Comments per
  `comment-hygiene` Mode 1.
- Add a regression test that fails before the fix and passes after, in the
  existing test file of the changed code. For a ROCm-only bug, the test must
  run on an AMD device description or a real AMD GPU (see `run-xla-tests`,
  "Choose the tests").
- Keep the CUDA and ROCm paths in step when the change touches one of them.

## 7. Prove it

- Red -> green: the failing case and the new test, the same command as step
  4, with the fix applied.
- Flaky failures only: revert the fix (`git stash`), confirm red again at the
  same repetition, reapply. A green that survives the revert means the fix
  is not what made it pass; go back to step 5.
- Perf: A/B with `run-hlo-perf-rbe` on one worktree, toggling the diff.
- Then the tests the change can affect, chosen as in `run-xla-tests`. A
  failure there that also fails at the base is not this change's; say so.
- Lint only with tools already installed (`command -v clang-format
  buildifier`): `git clang-format <base>` (changed lines only, as CI does;
  CI pins 17.0.6, skip if the local version differs), `buildifier` on changed
  BUILD files. Never install them; CI checks both.

## 8. Ship

- Commit on the branch: subject per `create-pr` step 4.
- Don't cite private trackers in the commit or PR text: no internal GitHub
  issues (e.g. `AMD-ROCm-Internal/...`), no JIRA tickets (keys or URLs). The
  PR body is reused upstream. Link them only in the report.
- PR: with `create-pr` (draft) when asked or confirmed; with `--no-pr` or
  without authorization, stop at the local commit and print the
  `create-pr` invocation.
- Issue comment (root cause, fix, PR link): draft it into the report; post
  only if asked.

## 9. Report and clean up

- Problem statement, root cause (file:line), the fix (branch, commit, PR),
  the evidence (commands, red/green results, RBE invocation links), tests not
  run and why, open PRs or commits found in step 2, and every assumption
  taken without a human.
- Bazel cost and cleanup per `bazel-hygiene` sections 5-6: stop the servers
  of worktrees this run created. Keep the worktree while its PR is open.
