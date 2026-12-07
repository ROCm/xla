---
name: patch-handoff
description: Protocol for handing off a confirmed code fix to a deterministic workflow step - capture it as a patch file, base branch, PR title and body, since the agent itself never commits, pushes, or opens the PR. Read and followed by respond-to-mention and respond-to-issue once they have a change in the working tree they're confident belongs in a PR - not meant to be invoked standalone.
---

# Patch handoff protocol

<!-- used by: respond-to-mention, respond-to-issue (the only two task skills that can end with a code change) -->

Assumes you already have a confirmed fix applied, unstaged, in the working
tree. Not meant to run standalone; read and follow it from the task skill
that pointed you here. Only reached if you actually end up with a change
you're confident belongs in a PR - skip this entirely (go straight to your
reporting step) for a purely investigative ask, a verify attempt that
didn't pan out, or anything else with no code change.

**You do not commit, push, or run `gh pr create` yourself** - that is a
hard rule, not a simplification of convenience. The first time this was
tried directly, Claude Code's own Bash permission check rejected the
command outright ("A variable in braces in this command can't be checked
before it runs") the moment it needed to reference a token, and there is no
variable-free way to write an authenticated `git push`/`gh pr create`
yourself. Instead, a deterministic `apply_patch_and_open_pr` (or
`apply_auto_verified_patch`) job the calling workflow runs afterward does
all of that - plain shell, no agent, no permission check to fight - working
from the patch file you leave behind. That job runs in a separate job from
this skill's own (a reusable-workflow invocation can't share a runner
filesystem with whatever calls it), so the calling workflow uploads
whatever you leave at the fixed paths below as an artifact, which the apply
job then downloads. None of that is your concern; you only need to write
the files.

1. **Capture the fix as a patch**, nothing else. List every path your fix
   touched (modified, created, or deleted) explicitly - **never a bare
   `git diff` with no pathspec, and never `git add -A`:**
   ```
   git add -N -- <any brand-new file(s) your fix created>
   git diff -- <every path your fix touched: modified, created, deleted>
   git reset -- <any brand-new file(s) from the first line>
   ```
   (skip the `add -N`/`reset` lines entirely if your fix created no new
   files - just `git diff -- <touched paths> > /tmp/claude_fix.patch`.)

   **Do not use `git add -A`.** Every job that runs this skill works in a
   checkout that also has this pipeline's own `rocm-dev-infra` tooling
   overlaid on top as untracked, non-ignored files (`.github/workflows/...`,
   `build_tools/rocm/...`, `ci-metrics/`, `debug_tools/`, `perf-metrics/`,
   `perf_tools/`, `scaling_book/`, plus a restored `.claude/`) - see
   `claude_issue_triage.yml`'s overlay step. None of that is your fix. A
   bare `git add -A` stages all of it too, so `claude_fix.patch` ends up
   adding the whole pipeline tree as new files on top of the real fix.

   **Do not use a bare `git diff` with no pathspec either - not even after
   avoiding `-A`.** Two problems, both confirmed in production
   (ROCm/xla#1720):
   - It only shows changes to files Git already tracks, so it silently
     omits any brand-new file your fix created, and the patch then can't
     recreate that file wherever it's applied. `git add -N` (intent-to-add)
     marks just the path(s) you name as tracked, without staging their
     content - enough for `git diff` to include them as new-file additions.
   - The checkout has more already changed in the working tree than just
     your fix, independent of the overlay above: `claude_issue_triage.yml`
     restores `.claude/` from this pipeline's own branch, which replaces
     the tracked `.claude/skills` **symlink** with a real directory - Git
     sees that as a deletion of the symlink. `AGENTS.md` is also missing
     from the working tree in these jobs. A bare `git diff`, with no
     pathspec, picks up both of these as part of "your" patch even though
     you never touched either file - and `validate_solution`'s later
     `git apply --check` then fails, or (for a `main`-targeted fix from the
     manual paths) the opened PR deletes `AGENTS.md`.

   Naming only the paths you actually touched in the `git diff --`
   invocation itself avoids all of this, deterministically, regardless of
   whatever else is sitting in the working tree. `git reset -- <those
   paths>` immediately un-marks any `-N`'d new files again, leaving the
   working tree exactly as it was - still just the fix applied, nothing
   staged or committed. The working tree should have exactly the fix
   applied and nothing else touched at this point, so this is exactly the
   fix, no more - don't `git commit`/`git checkout -b` anything.

2. **If (and only if) your skill's patches can target more than one base
   branch** (`respond-to-issue` - the overlaid `rocm-dev-infra` tooling vs.
   the actual `main` XLA tree; skip this sub-step entirely otherwise, e.g.
   `respond-to-mention`, whose patches always target `ROCm/xla`'s own
   `main`): decide which branch this patch actually belongs to and record
   it:
   ```
   echo main > /tmp/claude_pr_base.txt
   ```
   or
   ```
   echo rocm-dev-infra > /tmp/claude_pr_base.txt
   ```
   Write exactly one of those two literal words, nothing else. See your own
   skill for how to make that decision from the paths you touched. Always
   write this file whenever you write `/tmp/claude_fix.patch`, if your
   skill has this sub-step at all - there's no good default to silently
   fall back to if you skip it.

3. **Write the PR title and body to two more plain files** - fixed,
   literal paths, no variables needed to produce them:
   ```
   cat > /tmp/claude_pr_title.txt <<'EOF'
   [WIP] <one-line summary of the fix>
   EOF
   cat > /tmp/claude_pr_body.txt <<'EOF'
   <openxla/xla's own PR template, filled in - see shape below>
   EOF
   ```
   The workflow treats **the mere existence of a non-empty
   `/tmp/claude_fix.patch`** as "there is a change to apply" - if you reach
   this step, always write every file this protocol calls for (patch, base
   branch if applicable, title, body); if you stop earlier, never create
   any of them. If `/tmp` isn't writable in this sandbox, write them under
   `debug_tools/claude_scratch/` instead and say so plainly in your own
   report step, since in that case the workflow's upload step won't find
   them at all - no patch will reach the apply job, so mention that
   explicitly rather than letting the report imply a PR is coming.

   PR body shape - fill in `openxla/xla`'s own pull request template with
   real, specific content under every heading it asks for, never leaving
   one of its placeholder prompts in place and never substituting a
   different shape of your own. Read the template itself rather than
   recalling it from memory - it can change upstream, and a stale copy here
   would silently drift from it:
   ```
   cat .github/pull_request_template.md
   ```
   (present at the checked-out ref if it's `openxla/xla`-derived; if it's
   missing - a different repo, or a ref old enough to predate the template
   - fetch it directly instead:
   `gh api repos/openxla/xla/contents/.github/pull_request_template.md
   --jq '.content' | base64 -d`).

   **Keep every section short - one or two sentences, not paragraphs.**
   This is a PR description a reviewer skims to decide whether to look
   closer, not a lab notebook: no tables, no flag-by-flag command dumps, no
   restating the whole investigation. That detail already lives in the
   issue your closing line links back to.

   Two things the template itself doesn't spell out, so apply them
   yourself: for its "Kind of Contribution" section, pick exactly the one
   that applies and delete the rest (its own instruction, easy to skip by
   accident) rather than leaving all the options listed; and omit its
   "Benchmark" section entirely unless the kind is a Performance
   Improvement - it doesn't apply otherwise, the same way a human filling
   this out by hand would leave it out rather than writing "N/A". For
   "Unit Tests"/"Execution Tests" specifically, name the target and the
   one-line result (e.g. "`//xla/service:foo_test`, red before the fix,
   green after, red again on revert") - not the full command or every flag
   used. After the template's own sections, add one closing line disclosing
   how this was produced and verified, with a link back to the issue - see
   your own skill's reporting step for the exact wording, since that
   differs by how the change was actually verified.

4. **The workflow applies this patch directly on top of the exact commit/
   branch it was generated from** (whatever you recorded in step 2, or the
   single implicit target if your skill has no base-branch step), then
   pushes the resulting commit as a new branch into `ROCm/xla` (the only
   repo it can push to) and opens a draft PR against it. Not your call to
   make beyond the files above - the actual push/PR mechanics are baked
   into the workflow step itself, and should essentially never fail to
   apply, since it's the same patch against the same commit it was
   generated from.
