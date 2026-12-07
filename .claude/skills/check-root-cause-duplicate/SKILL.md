---
name: check-root-cause-duplicate
description: Given a short, pre-gathered comparison file (new CI failures' log excerpts next to candidate already-analyzed issues' root causes), decides which new failures - if any - are actually the same underlying root cause as a candidate, under a different job/step signature. Pure text judgment, no tool use beyond reading its input and writing its answer. Use when invoked by rocm_infra_monitor.yml's check_duplicates job, as a second, cheap filter layered on top of (never instead of) that pipeline's own job/step-signature dedup.
argument-hint: "[input-file] [output-file]"
allowed-tools: Read, Write
---

# Check for root-cause duplicates

## Arguments

Two values, space separated: `INPUT_FILE OUTPUT_FILE`. The invoking prompt
restates both on their own labeled lines - read them from there, not by
splitting `$ARGUMENTS` positionally.

- `INPUT_FILE`: already written by `collect_duplicate_candidates.sh` before
  you were invoked. Two sections: "New failures" (each with a signature and
  a short log excerpt) and "Candidate existing issues" (each an issue
  number, title, and a root-cause excerpt from its own final report).
- `OUTPUT_FILE`: where to write your answer.

## What to do

Read `INPUT_FILE`. For each new failure, decide whether it is confidently
the **same underlying root cause** as one of the candidate issues - not
merely the same failure category, not merely a superficially similar
symptom (two unrelated timeouts are not a match; two crashes in unrelated
files are not a match). Judge from the actual substance: the same upstream
breakage, the same bug, the same infra incident, described in different
words or surfacing on a different job/step.

Be conservative. If you are not confident, do not report a match for that
failure - omit it rather than guess. A wrong "duplicate" buries a genuinely
distinct failure under the wrong tracking issue; a missed-but-real
duplicate just means the normal (more expensive) debug path runs once
more, which is the safe direction to err in.

Write `OUTPUT_FILE` as a single JSON array, nothing else - no markdown
fence, no prose before or after. Each element:

```json
{"signature": "<the exact signature text from INPUT_FILE>",
 "matched_issue_number": <the candidate's issue number, as an integer>,
 "reason": "<1-2 sentences, specific enough that a human can judge the match without re-reading INPUT_FILE>"}
```

Omit any new failure with no confident match. If nothing matches at all,
write an empty array: `[]`.

This is the only output expected of you - no comments, no labels, no other
GitHub writes. The caller (`apply_duplicate_matches.sh`) validates your
answer against the actual candidates it offered (never trusting a
signature or issue number it didn't itself provide) and does every GitHub
write itself.
