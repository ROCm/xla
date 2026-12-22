---
name: prioritize-infra-issues
description: Given a pre-gathered file describing every open ROCm infra-monitor issue (category, current priority, age, recurrence in recent nightlies, latest analysis outcome, PR state, duplicates), assigns each a P0-P3 priority by a fixed rubric with a one-line reason. Pure text judgment, no tool use beyond reading its input and the rubric and writing its answer. Use when invoked by rocm_infra_prioritize.yml.
argument-hint: "[input-file] [output-file]"
allowed-tools: Read, Write
---

# Prioritize open ROCm infra-monitor issues

## Arguments

Two values, space separated: `INPUT_FILE OUTPUT_FILE`. The invoking prompt
restates both on their own labeled lines - read them from there.

- `INPUT_FILE`: written by `collect_prioritize_input.sh`. A header with the
  recurrence window, then one `--- Issue #N ---` block per open issue.
- `OUTPUT_FILE`: where to write your answer.

## What to do

1. Read `priority-rubric.md` next to this file. It defines P0-P3; apply it
   as written, don't invent levels or rules.
2. For **every** issue in `INPUT_FILE`, pick one priority. Use the evidence
   in its block:
   - `Labels` carries the category (`nightly-build-failure`,
     `nightly-test-failure`, `nightly-config-failure`,
     `nightly-infra-failure`, `rbe-node-health`), the current
     `priority:Px`, and `rocm-infra-duplicate-root-cause` for duplicates.
   - `Recurrence` is the strongest signal. Many failing days in the window
     means a persistent problem; `last on` long before the end of the
     window means it may be gone.
   - `Latest analysis outcome`, `Draft PR opened` and `Human comments` say
     where the work stands, not how urgent it is, except where the rubric
     says otherwise.
   - `Open duplicates pointing here` counts as more affected configs.
   - `Pinned by a human request: true` means a person set this priority
     through `@claude priority`. Return its current priority unchanged; it
     is still useful as a reference point for ranking the others.
3. Keep the current priority unless the evidence supports a change. Churn
   costs reviewers attention: move an issue only when a rubric rule clearly
   puts it at another level, and name that rule in the reason.
4. Rank relative to each other too: if everything looks P1, the rubric is
   being read too loosely. Most one-off infra glitches end up P3.

Write `OUTPUT_FILE` as a single JSON array, nothing else - no markdown
fence, no prose. One element per issue in `INPUT_FILE`:

```json
{"issue_number": 1622,
 "priority": "P0|P1|P2|P3",
 "reason": "<one sentence: the rubric rule and the evidence, e.g. 'tsan race seen on 6 of 7 days; sanitizer finding recurring 3+ times -> P1'>"}
```

This is the only output expected of you - no comments, labels or other
GitHub writes. `apply_priorities.sh` validates every entry against the
issues it offered and does all GitHub writes itself.
