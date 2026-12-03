---
name: comment-hygiene
description: Keep code comments short and useful - state what the code can't say on its own, never how the change was made. Follow while writing or editing code, and run over the diff before a commit or push to trim the comments it added (deslop). Use when writing comments, or when asked to clean up, trim, deslop or review comments in a change.
argument-hint: "[git ref or range, default: uncommitted changes plus branch vs merge base]"
---

# Comment hygiene

A comment earns its place only if a reader of the code would be worse off
without it.

## Rules

Keep a comment only when it says something the code can't:

- why the code is this way and not the obvious way: a constraint, a hardware
  or library quirk, an invariant, a non-obvious ordering requirement;
- a contract the signature doesn't show: units, ownership, thread safety,
  what a null/empty/negative value means, what the caller must guarantee;
- a reference a reader needs: bug or issue link, spec section.

Delete or rewrite comments that:

- restate the code (`// Increment the counter.`, `// Return the result.`,
  `// Loop over all fusions.`);
- tell the story of the change: "Fixed", "Now we", "Changed to", "Updated",
  "Previously this...", "As requested", "This was causing...", "Added
  support for", step numbering of what was done;
- describe the debugging or the alternatives tried: "We tried X but it
  failed", "After investigation", "This turned out to be";
- address the reviewer or the user instead of the reader: "Note:",
  "Important:", "Make sure to", "As you can see";
- hedge or pad: "basically", "essentially", "simply", "just", "in order to",
  "it is worth noting that", "this ensures that", "robust", "proper",
  "correctly", "gracefully", "comprehensive";
- repeat what a neighbouring comment, the function name or the header
  declaration already says;
- are banners or section headers around a few lines of code;
- comment out code instead of deleting it;
- explain a test by narrating its assertions; the test name says what is
  checked.

How to write the ones that stay:

- Tell why, not how. The code shows how.
- One line is the default. Two or three only for a real why. A paragraph
  only above a non-obvious algorithm or a public API.
- Present tense, about the code as it is now. Never about the edit.
- Only reference code that is here. No removed or old code ("the previous
  implementation", "used to"), no planned or future code ("will be used by",
  "once X lands"), no code elsewhere ("same as in foo.cc", "mirrors
  upstream"). It goes stale and the reader can't check it.
- ASCII only: no em/en dashes, arrows, curly quotes, ellipsis characters,
  math symbols or emoji. Use `-`, `->`, `"`, `...`, `<=`.
- Say the fact, not the conclusion: `// hipBLASLt rejects K < 16 on gfx950.`
  beats `// Handle edge case to ensure correctness.`
- Concrete names over descriptions: the flag, the function, the gfx target,
  the issue number.
- Google C++ style: `//` comments as full sentences with a period,
  `TODO(username): ...` or `TODO(b/123): ...`. Match the density of the
  comments already around it.
- Change history belongs in the commit message or PR description, not in the
  code.

## Mode 1: while writing code

Apply the rules as you write. Before finishing an edit, re-read every comment
you added and drop each one a reader wouldn't miss.

## Mode 2: before commit or push

1. Get the changed lines: the given ref/range, otherwise
   `git diff HEAD` (uncommitted) plus `git diff $(git merge-base HEAD <base>)`
   for the branch, where `<base>` is the upstream branch (`upstream/main`,
   `rocm/main`, `rocm-dev-infra`, whichever this branch is based on).
2. Look only at comment lines the diff adds or changes in C++ sources and
   headers. Leave pre-existing comments alone, even bad ones, unless the
   change made them wrong.
3. For each, apply the rules: keep, shorten, rewrite, or delete. When the
   code changed under an old comment, check the comment is still true.
   Find non-ASCII in added lines with
   `git diff -U0 <range> | grep '^+' | LC_ALL=C grep -nP '[^\x00-\x7F]'`.
4. Edit in place. Change comments only, never code, string literals, log
   messages or user-facing text. If a comment existed to explain confusing
   code, say so instead of deleting it; a rename may be the real fix.
5. Report a short list of `file:line` and what was done (trimmed, deleted,
   rewritten). Don't commit or push unless asked.

## Examples

Bad:

```cpp
// Fixed the issue where the autotuner would crash when no valid configs were
// found. Now we check if the configs vector is empty and, if it is, we
// gracefully fall back to hipBLASLt to ensure robust behavior.
if (configs.empty()) {
```

Good:

```cpp
// Small-K GEMMs have no valid Triton tiling on gfx950.
if (configs.empty()) {
```

Bad:

```cpp
// Step 2: Iterate over all the instructions in the computation and collect
// the ones that are fusions, so that we can process them later.
for (HloInstruction* instr : computation->instructions()) {
  if (instr->opcode() == HloOpcode::kFusion) fusions.push_back(instr);
}
```

Good (the code is the explanation, no comment):

```cpp
for (HloInstruction* instr : computation->instructions()) {
  if (instr->opcode() == HloOpcode::kFusion) fusions.push_back(instr);
}
```

Bad:

```cpp
// IMPORTANT: Note that we must acquire the lock here before calling
// Autotune(), otherwise there could be a race condition. This was the root
// cause of the flaky test failures we saw in CI.
absl::MutexLock lock(&mu_);
```

Good:

```cpp
// Autotune() mutates the shared cache.
absl::MutexLock lock(&mu_);
```
