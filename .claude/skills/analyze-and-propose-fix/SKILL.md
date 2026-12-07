---
name: analyze-and-propose-fix
description: Hard-capped at 5 minutes for Steps 1-2 (before any build): given a ROCm XLA nightly CI failure already classified by classify-nightly-failure, extracts the exact failing command/target, checks whether a later upstream commit or open PR already fixes it, and otherwise reads the implicated code for a likely root cause and possible fix. Full RBE reproduction/gdb debugging is optional and rarely fits the time budget, and is only attempted at all for a code-related category. Never writes to GitHub directly - writes its outcome, report, proposed fix (if any), and the exact reproduction command to files for a deterministic workflow step to post/validate. Use when invoked by the "analyze" job of rocm_infra_monitor.yml for one specific failed job/step, already classified.
argument-hint: "[ci-repo] [run-id] [job-id] [job-name] [step-name] [failure-url] [issue-number] [category] [prelim-root-cause]"
context: fork
agent: general-purpose
allowed-tools: Bash(gh api *), Bash(gh run view *), Bash(gh search prs *), Bash(gh pr diff *), Bash(gh pr view *), Bash(git *), Bash(build_tools/rocm/*), Bash(bazel *), Bash(gdb *), Bash(objdump *), Bash(grep *), Bash(cat *), Bash(timeout *), Read, Grep, Glob, Write, Edit
---

# Analyze a ROCm Nightly CI Failure and Propose a Solution

The commit that produced the failure is already checked out in the current
working directory - that is the repro environment for this whole skill.
It has already been classified into one of four categories by the
`classify-nightly-failure` skill, in an earlier, separate job - you are not
deciding the category, only using it (see `CATEGORY` below).

## Arguments

The caller passes nine values, space separated: `CI_REPO RUN_ID JOB_ID
JOB_NAME STEP_NAME FAILURE_URL ISSUE_NUMBER CATEGORY PRELIM_ROOT_CAUSE`.
`JOB_NAME` and `STEP_NAME` can themselves contain spaces and parentheses
(e.g. `execute-xla-ut-nightly (therock_release)`), so do not try to split
`$ARGUMENTS` positionally by whitespace - the invoking prompt also restates
each value on its own labeled line; read the values from there.

- `CI_REPO`: the repository the failing run and the issue live in
  (`ROCm/xla`) - use this for every `gh api` call, never `SOURCE REPO`.
- `RUN_ID` / `JOB_ID`: identify the failing job within `CI_REPO`.
- `FAILURE_URL`: link to the failing job, for reference in your report.
- `ISSUE_NUMBER`: the GitHub issue dedicated solely to this one failure
  signature (`JOB_NAME / STEP_NAME`). You never post to it directly - see
  Output contract below.
- `CATEGORY`: one of `nightly-build-failure`, `nightly-test-failure`,
  `nightly-config-failure` - `classify-nightly-failure` already excluded
  `nightly-infra-failure` from ever reaching this skill at all, since there
  is nothing in XLA/JAX code to analyze for that category. Gates Step 3
  (see below).
- `PRELIM_ROOT_CAUSE`: the preliminary, unverified one-line guess
  `classify-nightly-failure` already posted as a comment - context only,
  not something you need to re-derive, though Step 2 may end up confirming,
  refining, or contradicting it.

## IMPORTANT: scope and safety

- Invoke the `rocm-build-safety` skill
  (`.claude/skills/rocm-build-safety/SKILL.md`) and follow it for every
  build/test invocation in this skill (verifying an already-found fix in
  Step 2, reproducing in Step 3, debugging in Step 4) - it covers the
  rocmless container wrapping, the mandatory RBE strategy flag, narrowing
  to a single target, the `rocm_rbe` EngFlow hostname override, and scratch
  file cleanup.
- **Steps 1-2 (understanding what failed and analyzing, before any build)
  are hard-capped at 5 minutes of wall-clock time** - budget roughly 1
  minute for Step 1, 2-3 minutes for Step 2. Building/testing afterward
  (Step 3+) doesn't count against that 5 minutes, but the whole run still
  has to fit inside this step's own (longer) timeout, so treat Steps 3 and
  4 (full RBE reproduction, gdb) as something you only start if you're
  confident, from Step 2 alone, that a build+test will complete and you'll
  still have time to write Step 5's report afterward. Default to going
  straight from Step 2 to Step 5 with your best estimate.
- Debug only this one job/step. Do not try to fix unrelated red steps you
  notice along the way.
- **This skill never writes to GitHub directly** - no `git push`, no
  branch, no PR, no issue comment or edit of any kind. Every result is a
  file (see Output contract) that a separate, deterministic workflow step
  posts/validates afterward.
- This run also has a hard cap on agentic turns, on top of the 5-minute
  wall clock. If you notice you're repeating the same approach without
  learning anything new (re-running the same build, trying the same gdb
  script a third time with no new evidence, going back and forth between
  two hypotheses), stop and go straight to Step 5 with whatever you have (a
  "Possible fix" estimate or a "Not resolved" report) - don't let the run
  end with nothing written at all. A concrete partial finding beats
  silence.
- Never claim a fix works without having re-run the originally-failing
  target and observed it pass.

## Output contract

Write every file below under `/tmp/` (if `/tmp` isn't writable in this
sandbox, write them under `debug_tools/claude_scratch/` instead, cleaned up
at the end same as any other scratch file, and say so plainly in
`claude_report_comment.txt` since a workflow step won't find them anywhere
else).

| File | Written when | Content |
|---|---|---|
| `claude_outcome.txt` | always | exactly one line, one of the four literal strings `Fix found` / `Already fixed upstream` / `Possible fix (unverified)` / `Not resolved` |
| `claude_issue_title.txt` | always | exactly one line - see Step 5b |
| `claude_report_comment.txt` | always | the entire final-report comment body - see Step 5 |
| `claude_repro_command.json` | always (Step 1 always extracts one) | the exact original invocation, structured - see Step 1 |
| `claude_fix.patch` | whenever Step 2C (or 2A/2B with a locally-applicable diff) produces a concrete diff - see the hard requirement in Step 2 | `git diff -- <touched paths>` output (explicit pathspec, never a bare `git diff`), with any brand-new file(s) first marked via `git add -N` (never `git add -A` - see Step 2), nothing else |
| `claude_pr_title.txt` / `claude_pr_body.txt` | whenever `claude_fix.patch` is written | see Step 2's PR-draft note |

## Step 1 — Understand what actually failed

Fetch the failing step's raw log fresh - `classify-nightly-failure` saw only
a short excerpt of it, which was never passed to you, and you need the
exact command/flags, not just enough to categorize. CI logs routinely
contain raw ANSI color codes (Bazel, gtest, ...), and `gh api` refuses to
print a response containing them without `--allow-escape-sequences` -
always pass it for this and any other raw-log fetch:

```
gh api --allow-escape-sequences "repos/<CI_REPO>/actions/jobs/<JOB_ID>/logs" > job.log
```

Read it and extract:
- The exact `build_tools/rocm/run_xla_ci_build.sh ...` (or plain `bazel`)
  invocation that was run for the failing step. Match its *flags* verbatim
  rather than guessing matrix-specific ones (distro URL/hash, `gfx` target)
  - different nightly matrix legs use different values, and the log
  already has the real ones. Two exceptions:
  - **The target list.** See the "never build the full sweep" rule in
    `.claude/skills/rocm-build-safety/SKILL.md`: that invocation's own
    `-- //xla/...` covers the whole tree, and you always replace it with
    just the one failing target.
  - **`--config=rocm_rbe`.** Keep it, but for your own Step 2/3 invocations
    append the four host-override flags from
    `.claude/skills/rocm-build-safety/SKILL.md` (strip the `internal.`
    prefix from `actinolite.cluster.engflow.com`) - see that file for the
    exact flags and why. **Do not** include those four override flags (or
    `--strategy=TestRunner=remote,local`) in `claude_repro_command.json`
    below - the deterministic validator that reads it adds those itself,
    unconditionally, every time.
- The specific failing target(s) and, for a test, the specific failing test
  case/parameter - this is what you narrow every later bazel invocation to,
  and what goes in `claude_repro_command.json`.
- The error signature: a crash with a stack trace, a hang/timeout, a wrong
  numerical result, a build error, etc. This determines which debugging
  technique in Step 4 applies, and feeds your Step 5 report.

Immediately write `claude_repro_command.json`, regardless of how the rest
of this skill goes - a downstream deterministic job needs this even for a
"Possible fix" or "Not resolved" outcome discovered later, as long as there
ends up being a patch to validate against it:

```json
{"kind": "test|build",
 "command": "bazel|build_tools/rocm/run_xla_ci_build.sh",
 "target": "//xla/service/gpu:fusion_test",
 "flags": ["--config=rocm_rbe", "--test_filter=FooTest.Bar", "--test_timeout=900"]}
```
`kind`: `"test"` or `"build"`, whichever the original failing step actually
ran. `flags`: the verbatim matrix-specific flags, narrowed target removed,
excluding `--strategy=TestRunner=remote,local` and the 4 `rocm_rbe`
host-override flags (per the exception above).

## Step 2 — Check for an existing fix, then analyze and propose a solution

Within your remaining time budget (roughly 2-3 minutes - see above), do
three cheap checks using just git, `gh`, and reading code. This is the step
that produces your estimate; by default you go straight from here to Step
5.

**A. Check whether it's already fixed.** The checkout is a shallow clone of
the exact failing commit, so get a bounded amount of extra history first:
`git fetch origin <main-or-relevant-branch> --depth=200`. Do **not** run
`git fetch --unshallow` - on a repo this size that alone can burn the
entire time budget; if 200 isn't enough to reach a commit you need, that's
a sign to stop digging and report with what you have. Then:
- List what changed in the implicated file(s) since the failing commit:
  `git log <HEAD_SHA>..origin/<branch> --oneline -- <file(s)>`.
- Read the diff of any commit in that list that plausibly touches the
  failing area (`git show <sha>`) - a commit message mentioning the same
  test, the same crash, or the same symptom is a strong signal.
- If you find a commit that clearly fixes this exact failure: say so
  explicitly in your report (cite the commit SHA, its one-line summary, and
  the specific lines that fix it) instead of re-deriving the same fix from
  scratch. If time/turn budget allows, confirm it by checking out that
  commit and re-running the originally-failing target to observe it pass;
  state plainly in the report whether you verified this or are reporting it
  from the diff/commit message alone.

**B. If nothing is merged yet, check for a relevant *open* PR upstream.**
Someone may already be mid-flight fixing this in `openxla/xla` - worth a
quick, targeted search before spending the remaining budget re-deriving
the same fix from scratch:
- Build 1-2 narrow search terms from the error signature (Step 1): the
  specific implicated file's basename, the failing function/class/test
  name, or a short distinctive fragment of the error text. Prefer a
  file/symbol match over free text - PR titles/descriptions don't always
  mention the exact runtime error.
- Search open PRs: `gh search prs --repo openxla/xla --state open
  --limit 5 "<query>"`. If that returns nothing useful, try one narrower
  or differently-worded query - don't iterate endlessly, this is a quick
  check, not an exhaustive one.
- For each candidate, read the title first; only pull the full diff
  (`gh pr diff <number> --repo openxla/xla`) for the one or two most
  promising ones. A good candidate actually touches the exact failing
  file/function/line, not just something nearby or a drive-by refactor.
- If you find one that plausibly fixes this exact failure: note it in your
  report (Step 5) - PR number, link, and a one-line reason it looks
  relevant - and say explicitly that it is **unmerged and unverified**:
  nobody should wait on or rely on it without checking its own CI status
  and actually confirming it resolves this specific failure. This doesn't
  change the category/outcome on its own (an open PR is not "already fixed
  upstream" - that's reserved for a *merged* commit from part A); treat it
  as supporting evidence for a "Possible fix (unverified)" report instead,
  alongside or in place of your own code-read hypothesis from part C.
- If nothing relevant turns up after checking the top few results, say so
  in one line and move on - don't pad the report with a non-finding.

**C. If nothing already fixes it (merged or open)**, analyze the code
directly:
- From the error signature (Step 1): identify the specific file(s)/
  function(s) implicated - a stack trace frame, the HLO pass or emitter
  named in the error, the assertion that fired, or (for a test failure) the
  test's own source and the production code it exercises.
- Read those files. Look for something that would produce *this exact*
  symptom: a logic error (wrong comparison, off-by-one, inverted
  condition), a missing case in a switch/dispatch, a CUDA-only code path
  with no ROCm equivalent, a shape/dtype/type mismatch, a recently-changed
  default the failing configuration doesn't account for.
- **Hard requirement: if you find a concrete culprit here, write the fix as
  an actual diff (into `claude_fix.patch`, per the Output contract above),
  not only described in prose.** Spend a bit more of your budget on this
  than you might otherwise - the automatic validation pipeline downstream
  needs something to `git apply`; a prose-only description, no matter how
  precise, cannot be validated automatically. Still report it as a
  *hypothesis*, not a verified fix (see Step 5) - only fall back to
  describing it in prose, with no patch file, in a genuine
  budget-exhaustion case where writing the diff itself isn't feasible in
  the time left.
  - **Capture it with `git diff -- <every path you touched> >
    /tmp/claude_fix.patch`, after first `git add -N --` marking any
    brand-new file(s) the fix created - never a bare `git diff` with no
    pathspec, and never `git add -A`.**
    - A plain `git diff` (no `-N`) only shows changes to files Git already
      tracks - if your fix adds a brand-new file (a new ROCm-only code
      path, a new BUILD target), that file is silently missing from the
      patch and `validate_solution`'s `git apply` then can't recreate it,
      so the whole validation silently no-ops instead of testing your
      actual fix. `git add -N -- <new file(s)>` (intent-to-add) marks just
      those paths as tracked without staging their content, which is
      enough for `git diff` to include them as new-file additions.
    - **Do not use `git add -A`**: this checkout also has the
      `rocm-dev-infra` pipeline tooling overlaid on top as untracked,
      non-ignored files (`.github/workflows/...`, `build_tools/rocm/...`,
      `ci-metrics/`, `debug_tools/`, `perf-metrics/`, `perf_tools/`,
      `scaling_book/`, plus a restored `.claude/`), and `-A` would stage
      all of that too, polluting the patch with the whole pipeline tree.
    - **Do not drop the `-- <touched paths>` pathspec from the `git diff`
      itself, even after avoiding `-A`.** This checkout also has
      `.claude/skills` (a tracked symlink on `main`) replaced by a real
      directory, and `AGENTS.md` missing from the working tree - neither
      caused by your fix. A bare `git diff` with no pathspec picks up both
      as deletions anyway, which then makes `validate_solution`'s
      `git apply --check` fail (`patch_apply_failed`, permanently not
      retried) - confirmed in production (ROCm/xla#1720). Naming only the
      paths you actually touched avoids this regardless of whatever else is
      sitting in the working tree.

    Follow with `git reset -- <new file(s)>` to un-mark any `-N`'d files
    again so the working tree itself stays exactly as you left it (still
    just the fix applied, nothing staged or committed).
- If nothing in the code is a clear enough candidate after a genuine read
  (don't force a conclusion from a shallow skim, but don't keep reading
  indefinitely either - see the self-limiting rule above), say so plainly
  in Step 5 instead of reproducing from scratch, and write no patch file.

**If you wrote `claude_fix.patch`** (from 2A's merged-fix confirmation, or
2C's culprit), also write `claude_pr_title.txt` (`[WIP] <one-line summary>`)
and `claude_pr_body.txt`: fill in `openxla/xla`'s own pull request template
(`cat .github/pull_request_template.md`, or fetch it via `gh api
repos/openxla/xla/contents/.github/pull_request_template.md --jq '.content'
| base64 -d` if missing from this checkout) with real, specific content
under every heading - Summary, Justification, Kind of Contribution (pick
exactly the one that applies, delete the rest), Benchmark (omit entirely
unless the kind is a Performance Improvement), Unit/Execution Tests (name
the one target and "red before the fix" - a downstream job runs it to
confirm green). Keep every section to one or two sentences - a reviewer
skims this to decide whether to look closer, not a lab notebook. **Do
not** write any closing "verified by..." line - this patch has not been
independently validated yet; a later, deterministic step appends that line
itself, only once it actually has confirmed the fix.

## Step 3 (only if code-related) — Reproduce, narrowed to one target

Only attempt this step at all when `CATEGORY` is `nightly-build-failure` or
`nightly-test-failure` (i.e. the failure is code-related). For
`nightly-config-failure`, there is nothing to reproduce with a bare
build/test re-run that the Step 2 code read didn't already cover - skip
straight to Step 5 with your Step 2 analysis, regardless of remaining time
budget. When the category does qualify, this step is still gated by the
existing time budget below (optional, rarely reached within the 5-minute
cap) - the category check only decides whether it's in scope at all, not
whether there's time left to attempt it.

Re-run the extracted command narrowed to only the failing target (or
`--test_filter=`/`--test_arg=--gtest_filter=` for one test case), wrapped in
`docker exec rocmless-debug ...` (see
`.claude/skills/rocm-build-safety/SKILL.md` - this skill runs on the bare
host, the ROCm/Bazel toolchain only exists inside that container), adding:
- `--strategy=TestRunner=remote,local` (see
  `.claude/skills/rocm-build-safety/SKILL.md` - mandatory, this node has
  no GPU)
- `--nocache_test_results` (force re-execution, don't trust the remote
  cache)
- a generous `--test_timeout=<seconds>` if the failure might be a hang
- `--local_test_jobs=1` if not already present, to keep GPU contention out
  of the picture while narrowing down

This mirrors the pattern already explored manually in this repo's
`build.sh` / `build_debug.sh` scratch files (narrow to one target, one
`gtest_filter`, no repeat).

If it does not reproduce at all after a genuine attempt (correct flags,
correct commit, enough timeout), say so plainly in the final report instead
of forcing an inconclusive debugging session.

## Step 4 (optional, rarely reached) — Debugging techniques

Invoke the `gpu-debugging` skill (`.claude/skills/gpu-debugging/SKILL.md`)
and follow it (gdb crash/hang scripts via `--run_under`, VLOG
instrumentation, `objdump` disassembly for GPU-codegen bugs) - pick the
technique matching the error signature from Step 1. The VLOG module list is
worth adjusting to whatever subsystem Step 1 implicated, as explored in the
scratch `build_debug.sh` for an autotuner/codegen hang.

## Step 5 — Decide the outcome and write the final report

Write `claude_outcome.txt` as exactly one of the four literal strings
`Fix found`, `Already fixed upstream`, `Possible fix (unverified)`, `Not
resolved`, matching which of the four shapes below you're about to write -
get the literal string right, it's what the downstream workflow step and
`validate_solution`'s own gate scan for.

Write `claude_report_comment.txt` as:

```
<RESOLVED banner here, ONLY if outcome is "Fix found" or "Already fixed
upstream" - see below - omit this block entirely otherwise>

<!-- rocm-nightly-claude-debug:JOB_NAME / STEP_NAME -->
**Category:** <CATEGORY>
**Outcome:** <outcome>

<your actual report, as below>
```

For the marker and banner specifically:
- `<!-- rocm-nightly-claude-debug:JOB_NAME / STEP_NAME -->` - substitute
  the literal `JOB_NAME` and `STEP_NAME` values you were given, separated
  by ` / ` with no other change to the text. `collect_claude_debug_targets.
  sh`'s own Phase 2, and any later `@claude` follow-up, look for this
  marker **anywhere** in this comment's body - it doesn't need to be the
  first line, just present somewhere - so that this specific failure never
  gets analyzed a second time. Leaving it off, or using the wrong
  job/step text, would defeat that check.
- **RESOLVED banner** - only when the outcome is `Fix found` or `Already
  fixed upstream` (the failure is genuinely fixed, not merely suspected):
  prepend this block, as the very first lines of the comment, so a human
  scanning the issue's comment list sees it without opening anything:
  ```
  > **RESOLVED** — <one-line summary of the fix, matching your report
  > below - reuse its own outcome heading verbatim where possible, don't
  > write a new one from scratch. If Step 2A found a fixing commit,
  > working a short reference to it into this same line reads better than
  > a separate link line>
  > React 👍 if you want this dropped, or just ignore it - it's done.

  ```
  (blank line after, before the marker/category/outcome block). For
  `Possible fix (unverified)` or `Not resolved`, omit this block entirely
  - the comment starts directly with the marker line.

Keep the comment reasonably tight: GitHub caps a single comment body at
65536 characters - trim log excerpts, diffs, and backtraces to the lines
that actually matter rather than pasting whole blocks.

**Already fixed upstream** (found in Step 2A): report with:
- The root cause, as understood from the fixing commit.
- The fixing commit's SHA, one-line summary, and the specific lines that
  fix it (quote the relevant part of `git show <sha>`).
- Whether you independently confirmed it (re-ran the originally-failing
  target at that commit and observed it pass) or are reporting this from
  the commit diff/message alone - say which, plainly.

**Possible fix (quick estimate, unverified)** - the expected outcome given
the 5-minute budget, when Step 2B found a relevant open PR, Step 2C found a
plausible culprit from reading the code, or both, but there was no time to
reproduce and confirm anything: report with:
- If Step 2C found a culprit: the file/function you suspect and why -
  point at the specific lines, and note that the fix is attached as a diff
  (`claude_fix.patch`) per the hard requirement above.
- If Step 2B found a relevant open PR instead (or in addition): its number
  and link, a one-line reason it looks relevant, and an explicit note that
  it is unmerged and you did not verify it yourself - quote the specific
  part of its diff that addresses this failure rather than just a link.
- State plainly that this is an estimate - from reading the code, from an
  unverified open PR, or both - not a verified fix. Nobody should merge
  anything or rely on the open PR landing without reproducing/confirming
  first.
- End with a line telling a reviewer this will be verified automatically
  and how to ask for anything beyond that: `This will be verified
  automatically - no action needed for that. For anything else (a
  different approach, a deeper look, a specific thing to inspect), post a
  new comment on this issue starting with \`@claude <what you'd like
  investigated>\`.` `rocm_infra_monitor.yml`'s `validate_solution` job
  picks up this exact "Possible fix (unverified)" outcome - together with
  `claude_fix.patch` and `claude_repro_command.json` - on its own, right
  after this report is posted.

**Fix found** (you derived it yourself *and* verified it - only reachable
if Steps 2/3 actually ran and finished within budget): before reporting,
re-run the exact originally-failing target/test case one more time and
confirm it now passes. Then report with:
- A short root-cause summary.
- The fix as a diff, captured per Step 2's note (`git diff -- <touched
  paths>`, with any brand-new file(s) first marked via `git add -N` - never
  a bare `git diff` with no pathspec, and never `git add -A`), in a
  \`\`\`diff fenced code block (also captured verbatim in `claude_fix.patch`
  per the Output contract).
- The command you used to confirm it passes, and its outcome.

**Not resolved**: report with:
- The failure signature (crash / hang / wrong result / build error) and
  exactly which target/test case.
- What you ruled out and what you tried (be concrete - "ruled out X because
  Y", not "investigated further").
- The most useful evidence you gathered: a backtrace, a VLOG excerpt around
  the divergence point, or a kernel disassembly snippet - whichever applies.
- A concrete, specific suggestion for the next debugging step. Never end
  with a vague "could not reproduce" with no supporting detail.

Do **not** wrap anything in raw `~~strikethrough~~` for a resolved outcome
- GFM strikethrough is an inline construct and doesn't reliably span
headings or fenced code blocks, and the `Fix found` shape above has a
mandatory \`\`\`diff fenced block that would get garbled by it. The
RESOLVED banner above the comment already makes the resolution visible at
a glance in the issue's comment list; nothing else needs to change.

## Step 5b — Write the new issue title

The issue was created with a generic placeholder title
(`Nightly CI Failure: JOB_NAME / STEP_NAME`). Now that you've actually
analyzed it, write `claude_issue_title.txt` with something a human can
recognize at a glance in an issue list, without opening it: exactly one
line, `<one-line summary of what actually broke, ≤80 characters> (JOB_NAME
/ STEP_NAME)` - lead with the summary (that's the part worth scanning for;
the job/step suffix is there for cross-referencing with CI logs, not for
skimming) and keep it concrete and specific to this failure, e.g. `HSA
frame-buffer vs. HIP VRAM size mismatch on gfx950 (execute-xla-ut-sanitizers
(asan) / Test XLA [asan] [single_gpu])`, not a restatement of the category
label or something as generic as "test failure". Base it on whatever you
found in Steps 1-2, regardless of outcome - even a `Not resolved` report
usually has a concrete symptom (a specific crash, a specific wrong value, a
specific timeout) worth naming, which is more useful here than the raw
job/step string alone.

This is always safe to write, however you phrase it: every lookup that
needs to find this issue again keys off the `<!-- rocm-nightly-failure:
JOB_NAME / STEP_NAME -->` marker already sitting in the issue's body, never
the title - so a retitle here cannot break anything downstream, including a
later run finding this same issue again for a recurrence of the same
signature.
