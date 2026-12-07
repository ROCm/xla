---
name: patch-handoff
description: How to write the PR title and body once a captured patch (claude_fix.patch) already exists - filling in openxla/xla's own PR template with real content, never a placeholder. Read and followed by analyze-and-propose-fix, respond-to-mention, and respond-to-issue, each from their own differently-shaped Output contract for everything else - not meant to be invoked standalone.
---

# Writing the PR title and body

Assumes `OUTPUT_DIR/claude_fix.patch` already exists (confirmed, or an
unvalidated candidate - see your own skill's Output contract for which).
This is only the title/body-writing step - your own skill covers capturing
the patch itself, deciding a base branch if it needs to, and what happens
afterward.

Decide the one-line PR title (`[WIP] <one-line summary of the fix>`) and
**fold it into your own skill's `claude_result.json` manifest as
`"pr_title"`**, via the `Write` tool - see your own Output contract for
exactly when and alongside what else you write that file; it is not a
separate file here.

Write the PR body with the `Write` tool, to this exact path (substitute
your literal `OUTPUT_DIR` value - never `$RUNNER_TEMP`, which your Bash
tool refuses to expand for you - see your own skill's safety notes for
why):
```
OUTPUT_DIR/claude_pr_body.txt
```
containing:
```
<openxla/xla's own PR template, filled in - see shape below>
```
Always write it, and always fold `pr_title` into the manifest, whenever you
write `claude_fix.patch` - a downstream workflow step treats a non-empty
patch, not these, as "there's a change to apply", but still expects both
to exist by then.

Fill in `openxla/xla`'s own pull request template with real, specific
content under every heading it asks for, never leaving one of its
placeholder prompts in place and never substituting a different shape of
your own. Read the template itself rather than recalling it from memory -
it can change upstream, and a stale copy here would silently drift from
it:
```
cat .github/pull_request_template.md
```
(present at the checked-out ref if it's `openxla/xla`-derived; if it's
missing - a different repo, or a ref old enough to predate the template -
fetch it directly instead: `gh api
repos/openxla/xla/contents/.github/pull_request_template.md --jq '.content'
| base64 -d`).

**Keep every section short - one or two sentences, not paragraphs.** This
is a PR description a reviewer skims to decide whether to look closer, not
a lab notebook: no tables, no flag-by-flag command dumps, no restating the
whole investigation. That detail already lives in the issue your closing
line links back to.

Two things the template itself doesn't spell out, so apply them yourself:
for its "Kind of Contribution" section, pick exactly the one that applies
and delete the rest (its own instruction, easy to skip by accident) rather
than leaving all the options listed; and omit its "Benchmark" section
entirely unless the kind is a Performance Improvement - it doesn't apply
otherwise, the same way a human filling this out by hand would leave it
out rather than writing "N/A". For "Unit Tests"/"Execution Tests"
specifically, name the target and the one-line result (e.g.
"`//xla/service:foo_test`, red before the fix, green after, red again on
revert") - not the full command or every flag used.

After the template's own sections, add one closing line disclosing how
this was produced and verified, with a link back to the issue - see your
own skill's reporting step for the exact wording, since that differs by
how the change was actually verified. **If your fix is an unvalidated
candidate, not a confirmed one** (see your own Output contract - this
applies to `analyze-and-propose-fix` and `respond-to-mention`, never
`respond-to-issue`), write no closing line at all: a later, deterministic
step (`claude_validate_fix.yml`) appends it itself, only once it actually
confirms the fix.
