---
name: respond-to-mention
description: Hard-capped at 30 minutes of non-build decision-making - triggered when a human posts a new `@claude <instructions>` comment on a per-failure issue analyze-and-propose-fix created, asking Claude to act on that failure - verify the already-proposed fix, dig further (e.g. set a breakpoint and inspect - rocgdb/gdb attach is prohibited on the RBE cluster, but still fine directly against a host-built, non-GPU binary), try a different approach, or devise a new solution, per whatever the instructions literally say. If it ends up with a candidate fix, it applies it, captures it as a plain patch (plus a PR title/body, unverified), and stops there - a separate, deterministic workflow job (claude_validate_fix.yml) does the actual reproduce/apply/revert validation afterward and opens the draft PR if it holds up; this skill never builds/tests to confirm its own candidate, never commits, pushes, or opens a PR itself. Posts its findings (noting a candidate fix is queued for automatic validation, a plain "not applicable"/investigative statement, or whatever was actually investigated) as a new comment on the issue, and never repeats the exact same instruction once attempted. Use when invoked by the "respond_to_mention" job of rocm_infra_agent.yml for one specific comment carrying an `@claude` instruction.
argument-hint: "[ci-repo] [issue-number] [job-name] [step-name] [repository] [head-sha] [failure-url] [instructions] [instructions-hash]"
context: fork
agent: general-purpose
allowed-tools: Bash(gh issue edit *), Bash(gh issue comment *), Bash(gh label create *), Bash(gh api *), Bash(gh run view *), Bash(git *), Bash(docker exec rocmless-*), Bash(build_tools/rocm/*), Bash(bazel *), Bash(gdb *), Bash(objdump *), Bash(grep *), Bash(cat *), Bash(timeout *), Read, Grep, Glob, Write, Edit
---

# Respond to an @claude Follow-Up on a ROCm Nightly CI Failure

The commit that originally failed is already checked out in the current
working directory - that is both the repro environment and the base any
candidate fix you leave behind gets applied to and validated against.

## Arguments

The caller passes nine values, space separated: `CI_REPO ISSUE_NUMBER
JOB_NAME STEP_NAME REPOSITORY HEAD_SHA FAILURE_URL INSTRUCTIONS
INSTRUCTIONS_HASH`. `JOB_NAME`, `STEP_NAME`, and especially `INSTRUCTIONS`
can themselves contain spaces, punctuation, and quotes, so do not split
`$ARGUMENTS` positionally by whitespace - the invoking prompt also restates
each value on its own labeled line; read the values from there.

- `CI_REPO`: `ROCm/xla` - the repo the issue lives in, and the only repo any
  candidate fix you write in Step 2 is ever meant to land in (validated,
  applied, and turned into a PR by later, deterministic workflow steps -
  you don't push or open anything yourself), regardless of what
  `REPOSITORY` says (see below).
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
  PR-target rule in Step 2).
- `FAILURE_URL`: the original failing job, for re-fetching its log in Step
  1 if `analyze-and-propose-fix`'s report comment doesn't already spell out
  the exact command.
- `INSTRUCTIONS`: the literal text a human typed after `@claude` in a new
  comment on the issue - this is what actually governs what you do in Step
  1. Follow it specifically; don't substitute your own idea of what would
  be useful.
- `INSTRUCTIONS_HASH`: a short hash of `INSTRUCTIONS`, already computed for
  you - use it verbatim in the Step 0/Step 3 marker, don't recompute it.

## IMPORTANT: scope and safety

- Invoke the `rocm-build-safety` skill
  (`.claude/skills/rocm-build-safety/SKILL.md`) and follow it for any
  build/test/debugging you run yourself during a custom investigation
  (Step 1) - the default verify path (Step 2) never builds or tests
  anything itself; that happens afterward, deterministically, in
  `claude_validate_fix.yml`.
- **Step 1 (reading the instructions and deciding how to proceed, before
  any build) is hard-capped at 30 minutes of wall-clock time.** Whatever
  custom investigation `INSTRUCTIONS` calls for doesn't count against
  that, but the whole run still has to fit inside this step's own (much
  longer) job timeout.
- Only act on this one signature, per `INSTRUCTIONS` specifically. Do not
  go looking for other red steps or other comments on the issue.
- **You never run `git push`, `git commit`, `gh pr create`, or a build/test
  to confirm your own candidate fix - not as a shortcut, not even to
  "double check" something.** Claude Code's own Bash permission check
  rejects any command referencing a credential it can't verify ahead of
  time, so there's no variable-free way to write an authenticated
  `git push`/`gh pr create` yourself anyway - that's why no skill in this
  pipeline pushes or opens a PR itself. Validating a candidate causally
  (reproduce red, apply it, confirm green,
  revert, confirm red again) is `claude_validate_fix.yml`'s job, not
  yours, the same way `analyze-and-propose-fix` never validates its own
  "Possible fix (unverified)" candidates either - once you've captured a
  patch you're not fully certain of, stop and let the deterministic step
  decide. The PR it may open afterward only ever applies to, and targets,
  `ROCm/xla`'s own default branch (`main`) specifically - never
  `openxla/xla` directly, even though `REPOSITORY` almost always is
  `openxla/xla` (there's no push access upstream at all).
- The only other GitHub write is one new comment on the `ISSUE_NUMBER`
  issue (Step 3, your findings) via `gh issue comment <ISSUE_NUMBER>
  --repo <CI_REPO> --body-file <file>`. **Never edit the issue body or an
  existing comment.** If Step 0 finds this exact instruction was already
  acted on, make no GitHub writes at all.
- If you bail out partway through (budget exhausted, build infra failure
  during a custom investigation, etc.), leave the working tree exactly as
  Step 1 found it (no code changes applied) before reporting - a partial
  attempt with no code applied is always safer than one that silently
  leaves an untested change in place.

## Step 0 — Check whether this exact instruction was already acted on

Invoke the `already-handled-check` skill
(`.claude/skills/already-handled-check/SKILL.md`) and follow it, using
marker
`<!-- rocm-nightly-claude-mention:JOB_NAME / STEP_NAME:INSTRUCTIONS_HASH -->`
(substitute the literal `JOB_NAME`/`STEP_NAME`/`INSTRUCTIONS_HASH` values
you were given - ` / ` between `JOB_NAME` and `STEP_NAME`, `:` before the
hash, no other change). If no
marker for this signature is present at all, proceed to Step 1. Keep the
fetched comments around - Step 1 reads them too.

Note this is a *different* marker from the one `claude_validate_fix.yml`
checks before validating whatever candidate you leave behind (that one
also ends in `:auto`) - this one only guards against re-running this skill
on an instruction it already attempted, regardless of what became of any
candidate fix.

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
  instructions instead of the default verify path. `rocgdb`/`gdb` attach to
  the GPU test action itself is prohibited - it runs on the RBE cluster,
  where attaching a debugger has caused the GPU driver to hang permanently
  and unkillably (an RBE-virtualization-specific issue, not seen on regular
  nodes); use `.claude/skills/gpu-debugging/SKILL.md`'s techniques instead (reading
  crash output from the test log, the ROCR Debug Agent for hangs, VLOG
  instrumentation, `objdump` disassembly). `gdb`/`objdump` are still
  available directly against a host-built binary that doesn't need the
  ROCm toolchain or a GPU (e.g. `gdb --batch -ex 'break <file>:<line>' -ex
  run -ex bt -ex quit --args <binary> <args>`, run directly on the bare host
  - this debug runner has no GPU at all, so this only ever applies to a
  non-GPU binary in the first place). This may end with no code change at
  all (pure investigation - skip straight to Step 3 with your findings),
  or with a candidate fix. For the latter, Step 2's output contract works
  for any reproduction you can express as one `claude_repro_command.json`
  (a different `--test_filter`, a narrower target, extra flags, ...) - use
  it rather than trying to validate the candidate yourself; fall back to
  reporting it only in prose (no patch) for something that genuinely can't
  be expressed as one fixed repro command.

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
needs to capture a patch against the *original*, unmodified checkout.

## Step 2 — If you have a candidate fix: apply, capture, and hand it off unvalidated

*(Only reached when Step 1 found or produced a candidate fix. Skip straight
to Step 3 for a purely investigative ask with no fix.)*

You never build or test to confirm this candidate - `claude_validate_fix.yml`
(a separate, deterministic job, not this skill) does that afterward, the
same reproduce→apply→revert check `rocm_infra_monitor.yml`'s own
`validate_solution` job already runs for `analyze-and-propose-fix`'s own
candidates. Your job ends once you've left the candidate behind in the
exact shape it expects - the same Output contract `analyze-and-propose-fix`
already uses:

**Substitute your literal `OUTPUT_DIR` value (given at the top of your
prompt) everywhere below - never write or reference a shell variable like
`$RUNNER_TEMP` yourself: your Bash tool refuses any command containing one,
since it can't verify what it would expand to before running - confirmed
in production (ROCm/xla#1720), where this silently dropped every output
file this skill wrote.** Use the `Write` tool directly for every file
below, not a Bash heredoc/`echo`/`cat >`.

1. **Apply the fix** to the clean working tree: `git apply` for a
   \`\`\`diff\`\`\` block, or the `Edit`-based change from Step 1 for a
   prose-only fix. If a custom investigation left scratch files behind (an
   ad hoc build script, a `debug_tools/claude_scratch/` debug wrapper target),
   delete them now - before capturing, not merely before you finish; see
   `rocm-build-safety`'s own note on why this ordering matters.
2. **Capture it as a patch**, into `OUTPUT_DIR/claude_fix.patch`:
   ```
   build_tools/rocm/capture_fix_patch.sh diff OUTPUT_DIR/claude_git_baseline.txt OUTPUT_DIR/claude_fix.patch
   ```
   Never capture it by hand (`git add -A`, or a bare `git diff` with no
   pathspec) - see that script's own header comment for why;
   `claude_issue_triage.yml` already wrote `claude_git_baseline.txt` there
   for you, before Claude Code even started.
3. **Write `OUTPUT_DIR/claude_repro_command.json`**, the same shape
   `analyze-and-propose-fix`'s own Output contract uses, from the exact
   original invocation you recovered in Step 1 (or whatever different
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
   `rocm_rbe` host-override flags - `validate_proposed_fix.sh` (run later,
   not by you) adds those itself, unconditionally.
4. **Invoke the `patch-handoff` skill** (`.claude/skills/patch-handoff/
   SKILL.md`) to decide the PR title and write `OUTPUT_DIR/claude_pr_body.txt`,
   with no closing "verified by..." line (`claude_validate_fix.yml`
   appends that itself, only once it actually confirms the fix). No
   base-branch decision needed - your patches always target `ROCm/xla`'s
   own `main`.
5. **Write `OUTPUT_DIR/claude_result.json`** - the one manifest file this
   skill produces, in one shot:
   ```json
   {"outcome": "Possible fix (unverified)", "pr_title": "[WIP] <one-line summary>"}
   ```
   `outcome` must be exactly that literal string - it's what the downstream
   `claude_validate_fix.yml` job's own gate scans for; `pr_title` is what
   Step 4 just decided.

Then go straight to Step 3 and report that a candidate is queued for
validation - do not wait for or guess at a result.

## Step 3 — Report, as a new comment

Whether you ended up with a candidate fix, "not applicable", or just the
findings from a custom investigation: use the `Write` tool to write the
comment body below to `OUTPUT_DIR/response_comment.txt` (substitute your
literal `OUTPUT_DIR` value, not `$RUNNER_TEMP`), then post it as a **new**
comment - nothing to fetch or merge first:
```
gh issue comment <ISSUE_NUMBER> --repo <CI_REPO> --body-file OUTPUT_DIR/response_comment.txt
```

Build that comment as:
```
<!-- rocm-nightly-claude-mention:JOB_NAME / STEP_NAME:INSTRUCTIONS_HASH -->
**You asked:** <quote INSTRUCTIONS verbatim, or a tight paraphrase if it was long>

**What I did:** <one or two sentences - e.g. "applied the proposed fix and
queued it for automatic validation", or "set a breakpoint at <file>:<line>
and inspected <what>", or whatever actually happened>

<exactly one of:>
- 🔧 **Candidate fix produced** — queued for automatic validation. A
  follow-up comment will report whether it actually reproduces, fixes, and
  survives a revert.
- ❌ **Not applicable** — <you were asked to verify/try a fix, but there was
  nothing to try: no diff and no clear prose fix in the report, or the ask
  otherwise doesn't apply>
- 🔍 **Investigated, no fix proposed** — <findings from the custom
  investigation you were asked to do, with specific evidence: variable
  values at the breakpoint, a backtrace excerpt, whatever directly answers
  what was asked>
```
The marker is what Step 0 (and `claude_issue_triage.yml`'s pre-dispatch
check) scan the issue's comments for to know this exact instruction was
already attempted - get `JOB_NAME`/`STEP_NAME`/`INSTRUCTIONS_HASH` right,
same substitution rule as Step 0. You never know, and never claim, whether
a candidate actually holds up - `claude_validate_fix.yml` posts its own
follow-up comment with the real verdict (and the draft PR link, if
verified) once it's done, entirely outside your own execution.
