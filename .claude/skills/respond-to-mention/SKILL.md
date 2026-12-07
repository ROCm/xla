---
name: respond-to-mention
description: Hard-capped at 30 minutes of non-build decision-making - triggered when a human posts a new `@claude <instructions>` comment on a per-failure issue analyze-and-propose-fix created, asking Claude to act on that failure - verify the already-proposed fix, dig further (e.g. set a breakpoint and inspect), try a different approach, or devise a new solution, per whatever the instructions literally say. When just asked to verify, reproduces the original failure under heavy repetition (nightly GPU CI can be flaky), applies the proposed fix, confirms it goes green, reverts the fix, and confirms it goes red again - a differential check that the fix, not noise, is responsible. If it ends up with a change it's confident actually fixes the problem, writes it out as a plain patch file (plus a PR title/body) for a deterministic workflow step to apply onto ROCm/xla's own default branch (main) and open a draft "[WIP] ..." PR with openxla/xla's own PR template filled in - never commits, pushes, or opens the PR itself. Posts its findings (noting a verified fix is pending a PR, a plain "not applicable" statement, or whatever was actually investigated) as a new comment on the issue, and never repeats the exact same instruction once attempted. Use when invoked by the "respond_to_mention" job of rocm_infra_monitor.yml for one specific comment carrying an `@claude` instruction.
argument-hint: "[ci-repo] [issue-number] [job-name] [step-name] [repository] [head-sha] [failure-url] [instructions] [instructions-hash]"
context: fork
agent: general-purpose
allowed-tools: Bash(gh issue edit *), Bash(gh issue comment *), Bash(gh label create *), Bash(gh api *), Bash(gh run view *), Bash(git *), Bash(docker exec rocmless-debug *), Bash(build_tools/rocm/*), Bash(bazel *), Bash(gdb *), Bash(objdump *), Bash(grep *), Bash(cat *), Bash(timeout *), Read, Grep, Glob, Write, Edit
---

# Respond to an @claude Follow-Up on a ROCm Nightly CI Failure

The commit that originally failed is already checked out in the current
working directory - that is both the repro environment and the base you
eventually branch from if you end up with a verified fix.

## Arguments

The caller passes nine values, space separated: `CI_REPO ISSUE_NUMBER
JOB_NAME STEP_NAME REPOSITORY HEAD_SHA FAILURE_URL INSTRUCTIONS
INSTRUCTIONS_HASH`. `JOB_NAME`, `STEP_NAME`, and especially `INSTRUCTIONS`
can themselves contain spaces, punctuation, and quotes, so do not split
`$ARGUMENTS` positionally by whitespace - the invoking prompt also restates
each value on its own labeled line; read the values from there.

- `CI_REPO`: `ROCm/xla` - the repo the issue lives in, and the only repo
  the patch you write in Step 3 is ever meant to land in (applied and
  turned into a PR by a later, deterministic workflow step - you don't
  push or open anything yourself), regardless of what `REPOSITORY` says
  (see below).
- `ISSUE_NUMBER`: the issue dedicated to this one failure signature - you
  never edit its body (same rule as `analyze-and-propose-fix`), only ever
  post a new comment with your findings. The proposed fix you're asked to
  verify usually already lives in one of `analyze-and-propose-fix`'s own
  comments (its final-report comment, identifiable by the
  `rocm-nightly-claude-debug:` marker and a `**Outcome:**` line) - fetch
  **all** of the issue's comments (Step 1) rather than just its body.
- `JOB_NAME` / `STEP_NAME`: the failure signature, used for the mention
  marker below.
- `REPOSITORY` / `HEAD_SHA`: already checked out in the working directory -
  this is almost always `openxla/xla@<sha>`, **not** `ROCm/xla` (see the
  PR-target rule in Step 3).
- `FAILURE_URL`: the original failing job, for re-fetching its log in Step
  1 if `analyze-and-propose-fix`'s report comment doesn't already spell out
  the exact command.
- `INSTRUCTIONS`: the literal text a human typed after `@claude` in a new
  comment on the issue - this is what actually governs what you do in Step
  1. Follow it specifically; don't substitute your own idea of what would
  be useful.
- `INSTRUCTIONS_HASH`: a short hash of `INSTRUCTIONS`, already computed for
  you - use it verbatim in the Step 0/Step 4 marker, don't recompute it.

## IMPORTANT: scope and safety

- Invoke the `rocm-build-safety` skill
  (`.claude/skills/rocm-build-safety/SKILL.md`) and follow it for every
  build/test invocation in this skill outside of Step 2's
  `validate_proposed_fix.sh` call (which already wraps itself in the
  rocmless container and the mandatory RBE strategy/host-override flags) -
  that covers whatever custom investigation `INSTRUCTIONS` calls for
  instead of the default verify path, narrowing to a single target, and
  scratch file cleanup.
- **Step 1 (reading the instructions and deciding how to proceed, before
  any build) is hard-capped at 30 minutes of wall-clock time.** Step 2's
  validation (or whatever custom investigation `INSTRUCTIONS` calls for)
  doesn't count against that, but the whole run still has to fit inside
  this step's own (much longer) job timeout.
- Only act on this one signature, per `INSTRUCTIONS` specifically. Do not
  go looking for other red steps or other comments on the issue.
- **You never run `git push`, `git commit`, or `gh pr create` yourself -
  not as a shortcut, not even to "double check" something.** See Step 3 /
  `.claude/skills/patch-handoff/SKILL.md` for why and for what a
  deterministic workflow step does instead. That step only ever applies
  your patch to, and opens a PR against, `ROCm/xla`'s own default branch
  (`main`) specifically - never `openxla/xla` directly, even though
  `REPOSITORY` almost always is `openxla/xla` (there's no push access
  upstream at all). Nothing you do in this skill should assume otherwise:
  never try to push anywhere yourself, never force-push, never cause more
  than one PR to be opened, and the resulting PR is always a draft, never
  merged by anything in this pipeline.
- The only other GitHub write is one new comment on the `ISSUE_NUMBER`
  issue (Step 4, your findings) via `gh issue comment <ISSUE_NUMBER>
  --repo <CI_REPO> --body-file <file>`. **Never edit the issue body or an
  existing comment.** If Step 0 finds this exact instruction was already
  acted on, make no GitHub writes at all.
- `validate_proposed_fix.sh` (Step 2) already uses
  `--runs_per_test=20 --test_arg=--gtest_repeat=50 --nocache_test_results`
  (20 independent RBE sandboxes × 50 in-process repeats = 1000 total
  executions) for every validate attempt - this is what rules out "it just
  happened to pass this run" on inherently flaky nightly GPU CI, and you
  don't need to add these flags yourself for the default verify path. Only
  for a custom investigation that doesn't go through the script: use the
  same volume by default, and only scale it down if the target is slow
  enough that three cycles at this volume won't fit the job's timeout - say
  so plainly in the report (Step 4) if you do.
- Never claim a fix is verified without having completed the full
  red→green→red cycle yourself in this run (not from the original issue's
  own, earlier, unverified claim), and never write the Step 3 patch file
  (which leads directly to a PR) without `validate_proposed_fix.sh` (or,
  for a custom investigation, your own causality check) having confirmed
  it.
- If you bail out partway through (budget exhausted, build infra failure,
  etc.), leave the working tree exactly as Step 1 found it (no code
  changes applied) before reporting - a partial attempt with no code
  applied is always safer than one that silently leaves an untested change
  in place.

## Step 0 — Check whether this exact instruction was already acted on

Invoke the `already-handled-check` skill
(`.claude/skills/already-handled-check/SKILL.md`) and follow it, using
marker
`<!-- rocm-nightly-claude-mention:JOB_NAME / STEP_NAME:INSTRUCTIONS_HASH -->`
(substitute the literal `JOB_NAME`/`STEP_NAME`/`INSTRUCTIONS_HASH` values
you were given, ` / ` separator before the hash, no other change). If no
marker for this signature is present at all, proceed to Step 1. Keep the
fetched comments around - Step 1 reads them too.

## Step 1 — Read the instructions and decide how to proceed

Read `INSTRUCTIONS` carefully - it governs everything that follows. Find
`analyze-and-propose-fix`'s final-report comment among the ones Step 0 just
fetched (the one with the `<!-- rocm-nightly-claude-debug:... -->` marker
and a `**Outcome:**` line) - that comment's analysis is what Step 2 below
works from.

- **If `INSTRUCTIONS` is simply asking you to verify/try the fix that
  report already proposes** (e.g. "verify this", "try the fix", "does this
  work?") and doesn't call for anything more specific: find its "Possible
  fix (quick estimate, unverified)" or "Fix found" section (whichever is
  present - `analyze-and-propose-fix` only ever writes one of the two), then
  follow Step 2 below with the exact original invocation (see just below).
  - **If it has a \`\`\`diff\`\`\` fenced block**: that's the fix. You'll
    apply it with `git apply` in Step 2.
  - **If it's described in prose only** (the "Possible fix" shape allows
    this when the original analysis ran out of time to write the diff
    out): read the description and the file/function it points at, and
    implement the change yourself via `Edit`.
- **If `INSTRUCTIONS` asks for something else** - setting a breakpoint and
  inspecting specific state, digging into a particular hypothesis, trying
  a different approach than what's in that report, re-deriving root cause,
  or anything else a human might reasonably ask for - follow those literal
  instructions instead of the default verify path. `gdb`/`objdump` are
  available for this (e.g. `gdb --batch -ex 'break <file>:<line>' -ex run
  -ex bt -ex quit --args <binary> <args>` inside
  `docker exec rocmless-debug ...`, or against a host-built binary if the
  investigation doesn't need the ROCm toolchain; see
  `.claude/skills/gpu-debugging/SKILL.md` for more involved
  crash/hang/VLOG/disassembly patterns). This may end with no code change
  at all (pure investigation - skip straight to Step 4 with your findings),
  or with a fix you then still need to validate causally. For the latter,
  Step 2's `validate_proposed_fix.sh` call works for any reproduction you
  can express as one `claude_repro_command.json` (a different
  `--test_filter`, a narrower target, extra flags, ...) - reuse it rather
  than re-deriving the red→green→red cycle by hand; fall back to a manual
  cycle only for something the script's single fixed invocation genuinely
  can't express. Use your judgment on how much rigor still applies - the
  heavy-repetition causality check matters most when you're about to write
  a Step 3 patch and claim it's verified; it matters less for a request
  that's purely investigative.

Also recover the exact original invocation: the specific failing
target/test case and the full `build_tools/rocm/run_xla_ci_build.sh`/
`bazel` command and flags. That report comment usually already states this
plainly; if it doesn't spell out the flags verbatim, re-fetch the original
job's log instead of guessing:
```
gh api --allow-escape-sequences "repos/<CI_REPO>/actions/jobs/<job-id-from-FAILURE_URL>/logs" > job.log
```
(the numeric job ID is the part after `/job/` in `FAILURE_URL`).

Do not touch the working tree until you've decided your approach - Step 2
needs to capture a patch against, and then reproduce, the *original*,
unmodified failure first.

## Step 2 — Apply, capture, and validate the fix deterministically

*(Default method, used when Step 1 determined `INSTRUCTIONS` is a plain
verify ask, or any custom investigation that ends with a candidate fix to
validate causally. Skip straight to Step 4 for a purely investigative ask
with no fix.)*

This delegates the reproduce→apply→revert differential causality check to
`build_tools/rocm/validate_proposed_fix.sh` - the same deterministic script
`rocm_infra_monitor.yml`'s own `validate_solution` job uses for the
fully-automatic path - rather than restating that procedure by hand.

1. **Apply the fix** to the clean working tree: `git apply` for a
   \`\`\`diff\`\`\` block, or the `Edit`-based change from Step 1 for a
   prose-only fix.
2. **Capture it as a patch** - follow `.claude/skills/patch-handoff/SKILL.md`
   step 1 (run `build_tools/rocm/capture_fix_patch.sh diff
   /tmp/claude_git_baseline.txt /tmp/claude_fix.patch` - never capture it by
   hand).
3. **Revert the fix from the working tree** (`git apply -R
   /tmp/claude_fix.patch`, or `git checkout -- <file>` for a hand-written
   change) so the tree is the unmodified baseline again - the script needs
   to reproduce the *original* failure first.
4. **Write `/tmp/claude_repro_command.json`**, the same shape
   `analyze-and-propose-fix`'s own Output contract uses, from the exact
   original invocation you recovered above (or whatever different
   invocation your own custom investigation actually used - name the real
   target/flags you're testing, not necessarily the original nightly
   failure's):
   ```json
   {"kind": "test|build",
    "command": "bazel|build_tools/rocm/run_xla_ci_build.sh",
    "target": "//path/to:failing_target",
    "flags": ["--config=rocm_rbe", "--test_filter=FooTest.Bar"]}
   ```
   `flags` excludes `--strategy=TestRunner=remote,local` and the
   `rocm_rbe` host-override flags - the script adds those itself,
   unconditionally.
5. **Run the validator**:
   ```
   build_tools/rocm/validate_proposed_fix.sh \
     /tmp/claude_repro_command.json /tmp/claude_fix.patch /tmp/validate_outcome.txt
   ```
   - **Exit code 1**: a genuine infrastructure problem (RBE outage, docker
     exec failure, malformed input, ...), not a verdict on the fix. Stop
     here, skip straight to Step 4, and report it as such - don't guess an
     outcome from a failed run.
   - **Exit code 0**: read `/tmp/validate_outcome.txt` for exactly one of:
     - `never_reproduced` - nothing to differentially validate against;
       report "Not applicable - could not reproduce the original failure
       even without the fix."
     - `fix_insufficient` - still red with the fix applied; report "Not
       applicable - the fix was applied but the target still failed under
       the same repeated run." (working tree already clean - the script
       reverts on this outcome)
     - `not_caused_by_fix` - stayed green even after reverting; report "Not
       applicable - still green even after reverting the fix, so the
       earlier green wasn't caused by it (worker/cache noise, or the
       original failure itself was flaky)." (working tree already clean)
     - `patch_apply_failed` / `patch_out_of_scope` - the patch you just
       captured either doesn't apply cleanly, or touches `AGENTS.md`/
       `.claude/` (shouldn't happen for a patch captured fresh in step 2
       above, but the script checks regardless) - report this plainly as
       needing a human look; it points at a bug in how the patch was
       captured, not in the fix itself.
     - `verified` - full red→green→red confirmed; the fix is left
       re-applied in the working tree, and `/tmp/claude_fix.patch` already
       holds it - proceed to Step 3.

## Step 3 — If you have a verified fix: write it out as a patch for the workflow to apply

Only reached if you end up with a code change you're confident actually
fixes the problem - via Step 2's `validate_proposed_fix.sh` call reporting
`verified`, or via whatever causality check made sense for a custom
investigation. Not reached at all for a purely investigative ask with no
code change (go straight to Step 4 instead). The fix is currently applied
in the working tree, and nothing has been committed.

Invoke the `patch-handoff` skill (`.claude/skills/patch-handoff/SKILL.md`)
and follow it, **skipping its own step 1** - `/tmp/claude_fix.patch` is
already exactly what that step would produce, captured in Step 2 above,
and the script leaves the working tree with the fix re-applied, matching
step 1's own precondition. Also skip its base-branch-decision sub-step:
your patches always target `ROCm/xla`'s own `main`. For the closing line in
the PR body, use:
```
Automatically verified by reproducing the original failure under heavy
repetition, applying this fix (green), and reverting it (red again) to
confirm causality - see https://github.com/<CI_REPO>/issues/<ISSUE_NUMBER>.
```

The workflow applies the patch directly on top of `REPOSITORY@HEAD_SHA`
itself - the exact commit this very skill run just verified the fix
against, fetched fresh rather than reused from any branch tip. Rebasing
onto a later tip (`ROCm/xla`'s own `main`, or even `openxla/xla`'s) would
ship something that was never actually put through the red→green→red
cycle, so the workflow deliberately doesn't do that; it then pushes the
resulting commit as a new branch into `ROCm/xla` (the only repo it can push
to - `ROCm/xla` being a registered GitHub fork of `openxla/xla` is what
makes that branch's history acceptable there) and opens the PR against
`ROCm/xla`'s own `main`.

## Step 4 — Report, as a new comment

Whether you end up with a verified fix, "not applicable", or just the
findings from a custom investigation: post your report as a **new**
comment - nothing to fetch or merge first:
```
gh issue comment <ISSUE_NUMBER> --repo <CI_REPO> --body-file /tmp/response_comment.txt
```
(same `/tmp`-not-writable fallback as `analyze-and-propose-fix`: write it
inside the checkout instead, e.g. `debug_tools/claude_scratch/`, and clean
it up before finishing.)

Build that comment as:
```
<!-- rocm-nightly-claude-mention:JOB_NAME / STEP_NAME:INSTRUCTIONS_HASH -->
**You asked:** <quote INSTRUCTIONS verbatim, or a tight paraphrase if it was long>

**What I did:** <one or two sentences - e.g. "reproduced the original
failure under heavy repetition, applied the proposed fix (green), reverted
it (red again)", or "set a breakpoint at <file>:<line> and inspected
<what>", or whatever actually happened>

<exactly one of:>
- ✅ **Verified** — opening a draft PR with the fix now. A follow-up
  comment will link to it once opened.
- ❌ **Not applicable** — <the specific reason: never reproduced red /
  still red with the fix applied / stayed green after reverting it>
- ⚠️ **Could not validate** — <patch didn't apply, or touched
  `AGENTS.md`/`.claude/` (patch-capture bug, not a verdict on the fix), or
  `validate_proposed_fix.sh` hit an infrastructure problem - say which>
- 🔍 **Investigated, no fix proposed** — <findings from the custom
  investigation you were asked to do, with specific evidence: variable
  values at the breakpoint, a backtrace excerpt, whatever directly answers
  what was asked>
```
The marker is what Step 0 (and `claude_issue_triage.yml`'s pre-dispatch
check) scan the issue's comments for to know this exact instruction was
already attempted - get `JOB_NAME`/`STEP_NAME`/`INSTRUCTIONS_HASH` right,
same substitution rule as Step 0. For a verified fix, you don't need to
(and can't yet) include the real PR link or number - a separate,
deterministic workflow step posts its own follow-up comment with that link
once the PR actually exists, entirely outside your own execution.
