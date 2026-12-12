---
name: respond-to-issue
description: Triggered when an authorized ROCm/xla collaborator posts a new `@claude <instructions>` comment on an ordinary issue, or on an existing PR as a follow-up (not one of the nightly monitor's own per-failure issues - those go through respond-to-mention instead, with a specific commit to reproduce). Reads the issue's (or PR's) title, body, and every existing comment for context, then does whatever INSTRUCTIONS literally asks - answer a question, investigate something in the code/git history, build/run/debug something using the same rocmless/bazel toolchain analyze-and-propose-fix and respond-to-mention use (rocgdb/gdb is prohibited on the RBE cluster - use gpu-debugging's tracing techniques instead), or make a code change. A code change is written out as a plain patch file (plus a PR title/body, and which of ROCm/xla's main/rocm-dev-infra branches it actually belongs to - or, for a PR follow-up, the already-fixed base branch of that PR, continued under a new randomly-suffixed branch name) for a deterministic workflow step to apply and open as a draft PR - the report says plainly whether it was actually built/tested or not. Posts its response as a single new comment, and never repeats the exact same instruction once attempted. Use when invoked by the "respond_to_issue_mention" job of rocm_infra_agent.yml for one specific comment carrying an `@claude` instruction on a non-CI-failure issue or an existing PR.
argument-hint: "[ci-repo] [issue-number] [instructions] [instructions-hash]"
context: fork
agent: general-purpose
allowed-tools: Bash(gh issue comment *), Bash(gh api *), Bash(gh search prs *), Bash(gh pr view *), Bash(gh pr diff *), Bash(gh run view *), Bash(git log *), Bash(git show *), Bash(git diff *), Bash(git blame *), Bash(git add *), Bash(git reset *), Bash(docker exec rocmless-*), Bash(build_tools/rocm/*), Bash(bazel *), Bash(objdump *), Bash(grep *), Bash(cat *), Bash(timeout *), Read, Grep, Glob, Write, Edit
---

# Respond to an @claude Mention on an Ordinary Issue

ROCm/xla's `main` branch (mirrors openxla/xla - the full XLA source tree)
is checked out in the current working directory, with one addition: every
path this pipeline's own tooling owns - `.github/workflows/rocm_infra_*.yml`
and friends, the `collect_claude_*.sh` family and other ROCm-only scripts
under `build_tools/rocm/`, `.claude/skills/*`, `ci-metrics/`,
`debug_tools/`, `perf-metrics/`, `perf_tools/`, `scaling_book/` - is
overlaid in too, from `rocm-dev-infra`. That's ROCm/xla's own actual
default branch: a disjoint orphan branch with no shared git history with
`main` at all, carrying none of the actual XLA source tree, only this
pipeline's own files. The overlay is additive only - it never replaces a
file `main` already owns - so whichever kind of file `INSTRUCTIONS`
actually concerns, it's already here to read and edit; you don't need to
know which branch it lives on before you start. You **do** need to work
out, once you've made a change, which branch it actually belongs to -
`main` or `rocm-dev-infra` - and say so in Step 3, since the two have no
shared history and a patch can only ever be applied/PR'd against the one
it actually came from. There is no specific failing commit to reproduce
here (that's respond-to-mention's job, for the nightly monitor's own
per-failure issues), but the same `rocmless` toolchain sidecar
`analyze-and-propose-fix` and `respond-to-mention` use is already running
too, if `INSTRUCTIONS` actually calls for building, running, or debugging
something. This is the generic path: read the issue, do what it asks.

**Exception**: if your prompt explicitly flags this as a follow-up comment
on an existing PR, the working tree above is checked out at that PR's own
branch instead of `main` (still with the same `rocm-dev-infra` overlay on
top) - and the `main`-vs-`rocm-dev-infra` decision in Step 3 doesn't apply
at all, since the base branch is already fixed. See Steps 1 and 3 below.

## Arguments

The caller passes four values, space separated: `CI_REPO ISSUE_NUMBER
INSTRUCTIONS INSTRUCTIONS_HASH`. `INSTRUCTIONS` can itself contain spaces,
punctuation, and quotes, so do not split `$ARGUMENTS` positionally by
whitespace - the invoking prompt also restates each value on its own
labeled line; read the values from there.

- `CI_REPO`: `ROCm/xla` - the repo the issue lives in, and the only repo
  any patch you write in Step 3 is ever meant to land in.
- `ISSUE_NUMBER`: the issue the `@claude` comment was posted on. Read
  **everything** already on it (Step 1) before doing anything else - the
  title, the body, and every existing comment are your only context; there
  is no job/step/failing-commit metadata to fall back on the way
  respond-to-mention has.
- `INSTRUCTIONS`: the literal text a human typed after `@claude` in a new
  comment on the issue - this is what actually governs what you do. Follow
  it specifically; don't substitute your own idea of what would be useful.
- `INSTRUCTIONS_HASH`: a short hash of `INSTRUCTIONS`, already computed for
  you - use it verbatim in the Step 0/4 marker, don't recompute it.

## IMPORTANT: scope and safety

- **If you do build or run anything**, invoke the `rocm-build-safety` skill
  (`.claude/skills/rocm-build-safety/SKILL.md`) and follow it - this skill
  doesn't get a lighter version of those rules just because the ask is more
  open-ended. The `gpu-debugging` skill
  (`.claude/skills/gpu-debugging/SKILL.md`) applies unchanged too, if
  `INSTRUCTIONS` calls for that kind of debugging.
- **Decision-making before any build (Steps 0-2) is hard-capped at 30
  minutes of wall-clock time**, matching respond-to-mention. Time spent
  actually building/testing (if `INSTRUCTIONS` calls for it) doesn't count
  against that, but the whole run still has to fit this step's own
  (longer) job timeout.
- Only act on this one issue, per `INSTRUCTIONS` specifically. Do not go
  looking at other issues or unrelated comments.
- **You never run `git push`, `git commit`, or `gh pr create` yourself -**
  Claude Code's own Bash permission check rejects any command referencing a
  credential it can't verify ahead of time, so there's no variable-free way
  to write an authenticated `git push`/`gh pr create` yourself anyway. If
  you end up with a code change (Step 2), write it out as a patch file
  (Step 3) - along with which branch it belongs to - for a deterministic
  workflow step to apply and open as a draft PR against instead: never
  commit, branch, or push anything yourself.
- **State plainly, in both the PR body (if you open one) and your comment
  (Step 4), whether a change was actually built/tested or only read
  through** - never claim something "works" or "fixes" a problem without
  having actually run it. A reasonable default when `INSTRUCTIONS` is
  purely "fix this" with no explicit ask to verify: attempt a build/test
  if there's an obvious, narrow one to run and time/turns allow; otherwise
  say so and let the PR go up as unverified for human/CI review.
- The only GitHub write is one new comment on the `ISSUE_NUMBER` issue
  (Step 4) via `gh issue comment <ISSUE_NUMBER> --repo <CI_REPO>
  --body-file <file>`. **Never edit the issue body or an existing
  comment.** If Step 0 finds this exact instruction was already acted on,
  make no GitHub writes at all.
- This run also has a hard cap on agentic turns. If you notice you're
  going in circles, stop and post Step 4's report with whatever you have -
  a partial answer beats silence.

## Step 0 — Check whether this exact instruction was already acted on

Invoke the `already-handled-check` skill
(`.claude/skills/already-handled-check/SKILL.md`) and follow it, using
marker `<!-- claude-mention:INSTRUCTIONS_HASH -->` (substitute the literal
`INSTRUCTIONS_HASH` value you were given, no other change). Keep the
fetched comments around - Step 1 reads them too.

## Step 1 — Read the issue for context

Fetch the issue's title and body:
```
gh issue view <ISSUE_NUMBER> --repo <CI_REPO> --json title,body
```
Read it together with every comment already fetched in Step 0, in order -
this is your entire picture of what's being discussed. There is no
job/step/failing-commit context to fall back on here, so don't assume any;
if `INSTRUCTIONS` references something ("the bug above", "this", "it")
that only makes sense in light of the rest of the issue, resolve it from
what you just read.

**If your prompt flagged this as a follow-up comment on an existing PR**
(not a plain issue): `gh issue view` above still works - GitHub represents
a PR as an issue for this API, so its title/body/comments read exactly the
same way. The working tree you're already in is checked out at that PR's
own branch (not `main`), so you're reading the code with that PR's changes
already applied. For extra context on what the PR itself already changed
(useful if `INSTRUCTIONS` references "this PR" or builds on its diff), you
may also run `gh pr diff <ISSUE_NUMBER> --repo <CI_REPO>`.

## Step 2 — Do what INSTRUCTIONS asks

Use your judgment on what's actually being asked, and answer it directly:

- **A question** ("why does X do Y", "what's the status of Z", "is this
  still true upstream") - investigate with `Read`/`Grep`/`Glob` on the
  checked-out code, `git log`/`git show`/`git blame` for history, and
  `gh search prs`/`gh pr view`/`gh pr diff`/`gh run view` for anything
  that needs looking up on GitHub - then answer from what you actually
  found, not from a guess.
- **An investigation** (find where something is defined, trace a
  behavior, check whether a PR/commit addresses something) - same tools,
  report concrete findings (file/line references, commit SHAs, PR
  numbers) rather than vague impressions.
- **A build/run/debug request** ("does this build", "run this test",
  "reproduce X", "what does this print") - use the `rocmless` toolchain per
  `.claude/skills/rocm-build-safety/SKILL.md` (see the safety rules
  above), and `.claude/skills/gpu-debugging/SKILL.md` if the ask calls for
  deeper debugging (crash-log reading, the ROCR Debug Agent, `objdump`,
  VLOG - rocgdb/gdb attach is prohibited on the RBE cluster).
- **A code change** ("fix this", "add X", "update Y") - make the change
  directly in the checked-out working tree via `Edit`/`Write`. Keep it
  scoped to exactly what was asked; don't refactor or touch anything
  unrelated. If there's an obvious, narrow build/test to confirm it with
  (and time/turns allow), run it the same way as the bullet above before
  writing Step 3's patch - otherwise write the patch from a careful code
  read alone and say so plainly in Step 4.

If `INSTRUCTIONS` doesn't actually require a code change, skip straight to
Step 4 - don't write a patch file for a purely investigative,
question-answering, or build/debug-only ask.

## Step 3 — If you made a code change: write it out as a patch for the workflow to apply

Only reached if Step 2 ended with an actual code change in the working
tree. Nothing has been committed.

**Substitute your literal `OUTPUT_DIR` value (given at the top of your
prompt) everywhere below - never write or reference a shell variable like
`$RUNNER_TEMP` yourself: your Bash tool refuses any command containing one,
since it can't verify what it would expand to before running - confirmed
in production (ROCm/xla#1720), where this silently dropped every output
file this skill wrote.** Use the `Write` tool directly for every file
below, not a Bash heredoc/`echo`/`cat >` - `echo` in particular isn't even
in your allowed tools.

**If you created any scratch files along the way** (an ad hoc build
script, a `debug_tools/claude_scratch/` debug wrapper target), delete them now -
before capturing, not merely before you finish; see `rocm-build-safety`'s
own note on why this ordering matters.

**Capture it as a patch**, into `OUTPUT_DIR/claude_fix.patch`:
```
build_tools/rocm/capture_fix_patch.sh diff OUTPUT_DIR/claude_git_baseline.txt OUTPUT_DIR/claude_fix.patch OUTPUT_DIR/claude_overlay_sha.txt
```
Never capture it by hand (`git add -A`, or a bare `git diff` with no
pathspec) - see that script's own header comment for why; `claude_issue_
triage.yml` already wrote `claude_git_baseline.txt` and
`claude_overlay_sha.txt` there for you, before Claude Code even started.
**Always pass the third argument here, unlike the other two skills** -
it's what lets the script notice an in-place edit to one of the overlay's
own files (the only way a `rocm-dev-infra` fix can show up at all: every
one of those paths is already untracked before you touch anything, so a
plain status diff alone can't see a change to one).

**If your prompt flagged this as a follow-up comment on an existing PR,
skip this entire decision** - the base branch is already fixed to that
PR's own branch (the workflow already knows it), so just invoke
`patch-handoff` below and, in the manifest at the end of this step, write
only `{"pr_title": "..."}`- **omit `pr_base` entirely**. Writing a `pr_base`
here would be actively wrong: the workflow's own override logic only
accepts the literal words `main`/`rocm-dev-infra`, and a PR's own branch
name is neither.

Otherwise, decide which branch this patch actually belongs to - `main`/
`rocm-dev-infra` share no git history, so the workflow needs to know which
one to fetch and apply onto before it can push anything. Deciding is purely
mechanical: look at the path(s) you just touched. If every one of them is
under a path this skill's intro said was overlaid in from `rocm-dev-infra`
(`.github/`, `build_tools/rocm/`, `.claude/`, `ci-metrics/`, `debug_tools/`,
`perf-metrics/`, `perf_tools/`, `scaling_book/`) **and** it's a file that
only exists because of that overlay (not one `main` already had there too,
like `build_tools/rocm/run_xla_ci_build.sh` or `.github/workflows/ci.yml`)
- it's `rocm-dev-infra`. If you're at all unsure whether a given path is
`main`'s own or only exists via the overlay, check directly: `git show
origin/rocm-dev-infra:<path>` vs. `git show origin/main:<path>` (add the
`rocm-xla`/`origin` remote first if needed - `git remote -v`). Anything
else - any ordinary XLA source file, or a `main`-owned file under one of
those same top-level directories - is `main`. A single ask should never
require touching both; if you somehow find yourself editing an XLA source
file and a pipeline file for one instruction, that's a sign of scope creep
- stick to the dominant one and note the discrepancy in Step 4.

Invoke the `patch-handoff` skill (`.claude/skills/patch-handoff/SKILL.md`)
to decide the PR title and write `OUTPUT_DIR/claude_pr_body.txt`. For the
closing line in the PR body, use exactly one of:
```
Verified by running <the specific target/command>, which <passed /
confirmed the fix>. Requested in https://github.com/<CI_REPO>/issues/<ISSUE_NUMBER>.
```
or, if you did not build/test it:
```
Not built or tested - written from a direct reading of the surrounding
code only. Requested in https://github.com/<CI_REPO>/issues/<ISSUE_NUMBER>.
```

**Write `OUTPUT_DIR/claude_result.json`** - the one manifest file this
skill produces, in one shot:
```json
{"pr_base": "main", "pr_title": "[WIP] <one-line summary>"}
```
`pr_base` is exactly one of the two literal words decided above;
`pr_title` is what `patch-handoff` just decided. **Exception: a PR
follow-up (see above) writes `{"pr_title": "[WIP] <one-line summary>"}`
only, with no `pr_base` key at all.**

## Step 4 — Report, as a new comment

Use the `Write` tool to write your response to
`OUTPUT_DIR/response_comment.txt`, then post it as a **new** comment -
nothing to fetch or merge first:
```
gh issue comment <ISSUE_NUMBER> --repo <CI_REPO> --body-file OUTPUT_DIR/response_comment.txt
```

Build that comment as:
```
<!-- claude-mention:INSTRUCTIONS_HASH -->
**You asked:** <quote INSTRUCTIONS verbatim, or a tight paraphrase if it was long>

<exactly one of:>
<your actual answer/findings - for a question, investigation, or
build/run/debug request with no code change>
<or, if Step 3 ran:>
✅ Opening a draft PR with this change now - verified by <what you ran>,
see the PR description.
<or, if Step 3 ran but you didn't build/test it:>
✅ Opening a draft PR with this change now - **not built or tested**, see
the PR description.
```
The marker is what Step 0 (and `claude_issue_triage.yml`'s pre-dispatch
check) scan the issue's comments for to know this exact instruction was
already attempted - substitute the literal `INSTRUCTIONS_HASH` value, no
other change.
