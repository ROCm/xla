---
name: classify-nightly-failure
description: Given a short, pre-gathered file of one or more ROCm nightly CI failures' log excerpts, sorts each into exactly one of four categories (build/test/config/infra) and writes a one-line preliminary root-cause guess for each. Pure text judgment, no tool use beyond reading its input and writing its answer. Use when invoked by rocm_infra_monitor.yml's classify job, before any heavy checkout/build/reproduce work starts.
argument-hint: "[input-file] [output-file]"
allowed-tools: Read, Write
---

# Classify ROCm nightly CI failures

## Arguments

Two values, space separated: `INPUT_FILE OUTPUT_FILE`. The invoking prompt
restates both on their own labeled lines - read them from there, not by
splitting `$ARGUMENTS` positionally.

- `INPUT_FILE`: already written by `collect_classify_input.sh` before you
  were invoked. One section per failure: a `--- Signature: <job_name> /
  <step_name> ---` header followed by the last 200 lines of that failing
  step's own log.
- `OUTPUT_FILE`: where to write your answer.

## What to do

For **every** signature in `INPUT_FILE` - this is a forced choice, you must
produce exactly one element per signature, never omit one even if the log
excerpt looks ambiguous or unhelpful - sort it into exactly one of these
four categories:

- **`nightly-build-failure`** - the build itself didn't compile/link: a
  Bazel `ERROR: ... Compilation of rule '...' failed`, a linker error, a
  missing symbol. Nothing related to test *behavior*.
- **`nightly-test-failure`** - the build succeeded and a test genuinely
  failed: a gtest `[ FAILED ]` assertion/expectation, a wrong numerical
  result, a crash or hang *inside the test binary itself* (segfault,
  assertion, deadlock in the code under test).
- **`nightly-config-failure`** - the pipeline was configured wrong, not a
  bug in XLA/JAX: an undefined Bazel `--config` value, an incompatible flag
  combination, a missing `--repo_env`, a dependency/version mismatch, "no
  such package", a bad BUILD file.
- **`nightly-infra-failure`** - the CI infrastructure itself is at fault,
  not the code or its configuration: runner lost/cancelled, Docker image
  pull failure, network timeout to RBE/a registry, "No space left on
  device", OOM-killed, GPU unavailable/busy, RBE worker pool outage. A
  timeout counts here only if nothing in the log suggests the code itself
  hung - if it does, that's `nightly-test-failure` instead.

If more than one applies (e.g. an infra hiccup masked what might be a real
test failure), pick the one that is the more likely root cause - don't
hedge by picking the "safer"-looking one, this one choice drives whether a
failure gets any further automatic analysis at all downstream.

Also write a one-line, explicitly preliminary root-cause guess per
signature - a concrete guess from what the log excerpt shows (e.g. "the
step hit a 60-minute timeout with no output after the RBE remote_cache
handshake, which looks like an RBE connectivity issue rather than a hang in
the test itself"), not a restatement of the category. This is a hypothesis
a downstream step quotes verbatim in a preliminary comment - say only what
the excerpt actually supports, since nothing checks it further for
`nightly-infra-failure` specifically (see below).

Write `OUTPUT_FILE` as a single JSON array, nothing else - no markdown
fence, no prose before or after. Each element:

```json
{"signature": "<exact signature text from INPUT_FILE>",
 "category": "nightly-build-failure|nightly-test-failure|nightly-config-failure|nightly-infra-failure",
 "root_cause": "<1 sentence, preliminary, unverified>"}
```

This is the only output expected of you - no comments, no labels, no other
GitHub writes. The caller (`apply_classification.sh`) validates your answer
against the actual signatures it offered as input (never trusting one it
didn't itself provide) and does every GitHub write itself - including, for
any signature you classify as `nightly-infra-failure`, posting the
*terminal* report comment immediately, since that category gets no further
automatic analysis at all.
