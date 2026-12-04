---
name: create-pr
description: Open a PR on the downstream ROCm/xla repo (never openxla/xla) for the current branch - check it complies (branch named <username>/<feature>, comment hygiene, concise commit messages without Co-Authored-By), commit pending changes if there are any, use the description from xla-pr-description, and post a follow-up comment with a pre-filled openxla/xla compare link for sending it upstream. Use when asked to create, open or send a PR, or to commit and push a change to ROCm/xla.
argument-hint: "[feature-name] [--base main|rocm-dev-infra] [--ready]"
---

# Create a PR on ROCm/xla

PRs go to `ROCm/xla` only. Never push to or open a PR on `openxla/xla`; the
upstream PR is left to the developer through the compare link (step 8).

The work may be anywhere from uncommitted edits to a finished, pushed branch.
Do only the steps that are still needed, but always check the branch name,
commit messages and comments.

When running interactively, show what will be pushed (commits, title,
description) and get an explicit go-ahead before step 6. Agents running in a
workflow that already authorized PR creation proceed without asking.

## 1. Find the starting state

`<rocm-remote>` is the remote whose URL is `ROCm/xla` (`git remote -v`).
`<base>` is `<rocm-remote>/main` by default; `<rocm-remote>/rocm-dev-infra`
only for this CI/infra tooling (workflows, skills, `build_tools/rocm`
scripts). Fetch it first.

```bash
git status --short                          # uncommitted changes?
git log --oneline <base>..HEAD              # commits of this change
git rev-parse --abbrev-ref HEAD             # branch name
git rev-parse --abbrev-ref @{upstream}      # already pushed? (may fail)
gh pr list --repo ROCm/xla --head <branch>  # PR already open?
```

Stop and ask if there is nothing to send (no commits, no changes), or if
`<base>..HEAD` contains commits that clearly don't belong to the change
(stale base, unrelated work).

## 2. Branch name

Must be `<username>/<feature>`, lowercase, dash-separated, e.g.
`anurmukh/triton-kpack`. `<username>` is the developer's handle used on
their existing branches (`git branch -a --list '*/*'`), falling back to
`$USER`. An agent working without a developer uses `claude`.

- On `main`, `rocm-dev-infra` or a detached HEAD: create a branch at HEAD,
  `git switch -c <username>/<feature>`.
- Non-compliant name, not pushed yet: `git branch -m <username>/<feature>`.
- Non-compliant name, already pushed or with an open PR: don't rename on
  your own; report it and ask.

## 3. Comment hygiene

Run the `comment-hygiene` skill, Mode 2, over the whole change:
`<base>..HEAD` plus uncommitted edits.

## 4. Commit

Needed if there are uncommitted edits, or step 3 produced fixes.

```bash
git add <files>        # only files of this change, no stray scratch files
git commit -F <msg-file>
```

Comment fixes to a single unpushed commit go into it with `git commit --amend`,
not into a "fix comments" commit. Otherwise add them as a normal commit.

Commit message, for new commits and to check existing ones in
`<base>..HEAD`:

- Subject: `[Component] Imperative summary`, at most 72 characters, e.g.
  `[ROCm] Fall back to hipBLASLt when Triton finds no GEMM config`. Use the
  component tag of the code touched (`[ROCm]`, `[XLA:GPU]`, ...).
- Body only when the subject can't carry the point: one short paragraph of
  technical why (constraint, failure, effect), wrapped at 72. No how, no
  file list, no change story.
- No `Co-Authored-By`, `Signed-off-by` or "Generated with" trailers.
- ASCII only.

A non-compliant message on the last commit, not pushed yet: fix it with
`git commit --amend -F <msg-file>`. On earlier or pushed commits: report it
and ask instead of rewriting history.

## 5. Description

Run the `xla-pr-description` skill against `<base>` and use its output as
the PR body, unchanged except: if an agent wrote the change, the first line
is `#ai-generated` (required by openxla/xla `docs/contributing.md`). Don't
append any tool attribution footer. Title: the commit subject, or for
several commits one subject in the same format covering them.

Save title and body in a private temp dir, not fixed `/tmp` names:

```bash
d=$(mktemp -d)
printf '%s\n' "<title>" > "$d/title.txt"
# body from xla-pr-description -> "$d/body.md"
```

If a PR is already open, keep its title and body unless they are missing,
non-compliant, or the user asks to refresh them.

## 6. Push

Skip if the branch is pushed and up to date.

```bash
git push -u <rocm-remote> HEAD:refs/heads/<username>/<feature>
```

Never force-push a branch someone else owns. For your own branch after a
rebase or amend, use `--force-with-lease`.

## 7. Open the PR

If one is already open, reuse it (`gh pr edit` for a new title/body).
Otherwise:

```bash
pr_url=$(gh pr create --repo ROCm/xla --base <main|rocm-dev-infra> \
  --head <username>/<feature> \
  --title "$(cat "$d/title.txt")" --body-file "$d/body.md" --draft)
```

`--draft` unless asked for a ready PR (`--ready`).

## 8. Upstream compare link

Only for base `main`; `rocm-dev-infra` has no upstream counterpart, so skip
this step there. Skip if the PR already has this comment and title/body
didn't change.

```bash
title_enc=$(jq -rn --arg s "$(cat "$d/title.txt")" '$s|@uri')
body_enc=$(jq -rn --arg s "$(cat "$d/body.md")" '$s|@uri')
compare="https://github.com/openxla/xla/compare/main...ROCm:<username>/<feature>?quick_pull=1&title=${title_enc}&body=${body_enc}"
gh pr comment "$pr_url" --body \
  "To send this upstream, [open a PR on openxla/xla](${compare}) (title and description are pre-filled)."
```

For an existing PR, take title and body from it
(`gh pr view <n> --repo ROCm/xla --json title,body`). Branch names with `/`
go into the URL as is. If the link exceeds about 8000 characters, GitHub
rejects it; drop `&body=...` and say the description must be pasted from
this PR.

## 9. Report

Give the branch, commit SHAs, PR URL (new or existing), whether the
compare-link comment was posted, what the checks fixed, and anything
skipped or left non-compliant (pushed commits, renamed branch, tests not
run). Then `rm -rf "$d"`.
