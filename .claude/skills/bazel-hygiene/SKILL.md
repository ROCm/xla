---
name: bazel-hygiene
description: Rules for running Bazel economically on this machine - output bases (40-70 GB each), worktree reuse, A/B on one worktree, warm servers, CI's remote-cache keys, defined configs, killing and cleaning up servers, and reporting the cost. Read before any bazel, dev_tools/run_test.sh, rbe_hlo_eval.sh or bisect invocation (Bazel runs go through those scripts), and before creating a worktree to build in. Use when asked to build, test, benchmark or bisect XLA, to set up an A/B, or to free disk taken by Bazel.
---

# Bazel hygiene

The helper `dev_tools/bazel_output_bases.sh` (three directories up from this
skill's base directory; call it `$OB`) lists, stops and deletes output bases by
worktree name; see `dev_tools/README.md`.

## 1. Output bases are the expensive resource

Each one is 40-70 GB, even with `--remote_download_minimal` (external repos,
the ROCm tarball, runfiles trees), and a fresh one refetches every repo and
rebuilds every runfiles tree before the first test runs.

- **One output base per independent line of work, not one per attempt.** A
  worktree you created in this task is yours: reuse it for every later attempt
  without asking.
- **Reusing any other worktree needs the user's OK**: it may hold someone's
  unpushed work or another session's state. Before creating a worktree, look
  for one at the same or a nearby commit (`git worktree list`,
  `$OB list --no-size`) and propose it: path, branch and commit,
  `git status --short`, last use, and what you would do there; the alternative
  is a new worktree (~40-70 GB, a cold warm-up). Without an answer, create a
  new one. This includes an existing `worktrees/<ref>` that
  `run_test.sh --xla <ref>` or `rbe_hlo_eval.sh --xla <ref>` would reuse (and
  move, if detached).
- **A/B: one worktree, switch the state between runs**: `git apply <patch>` /
  `git apply -R <patch>` for a diff, `git checkout --detach <A>` /
  `<B>` for two commits. Each switch rebuilds only what differs (BUILD-only
  and test-only changes: nothing). Two worktrees only to run the arms at the
  same time, with the user's OK; then delete the second output base (§5) when
  its runs are done.
- `run_test.sh` and `rbe_hlo_eval.sh` share the worktree's output base,
  server and ROCm settings. A `--repo_env=ROCM_*`/`TF_ROCM_*` override reruns
  the ROCm repository rule (re-extracts the tarball) in that run and in the
  next one without it: keep an override on every run of the series.
- **Check disk first**: `df -h /`. Budget ~70 GB for a full `//xla/...` output
  base. If less is free, say so and ask before starting.
- Find output bases with `$OB list --no-size`, not `bazel info output_base`
  (it can start a server). Sizes: `$OB list` once, or `df` before and after;
  no repeated `du -sh`, which takes minutes per base.

## 2. Go through the scripts; keep the server warm

- Run Bazel only through `run_test.sh` ([run-xla-tests](../run-xla-tests/SKILL.md))
  or `rbe_hlo_eval.sh` ([run-hlo-perf-rbe](../run-hlo-perf-rbe/SKILL.md)). They
  hold the whole command line (CI's configs, ROCm settings, cache keys, the
  lock), so it is identical on every run. Add only targets and test-only flags
  (`--test_filter`, `--test_output`, `--runs_per_test`, `--keep_going`). Any
  other flag (`-c dbg`, `--copt`, a `--config`) drops the analysis cache; a
  startup option restarts the server. The one exception is a perf bisect's
  `bisect_run.sh` ([bisect-xla](../bisect-xla/SKILL.md)), which builds with
  its own flags.
- No separate `bazel build`. To check that a change compiles, run the tests
  that cover it; a non-test target passed to `run_test.sh` is built, and the
  run exits 4 (no tests).
- No ad-hoc `bazel query` / `cquery` / `info` / `shutdown` between runs; read
  paths from the filesystem (`<ob>/external/...`) instead.
- Do not flip configs within a series of runs that should share analysis (a
  `--config=ci_single_gpu` pattern vs listed targets, another backend).

## 3. Remote cache: match CI's action keys

- RBE actions hit CI's cache only with CI's `DOCKER_CACHEBUSTER` /
  `DOCKER_HOST_CACHEBUSTER` action envs (~1% hit rate without, a full rebuild).
  The scripts add them. If the CI image changed, update them in both from the
  latest nightly's `xla-bep-*` artifact (grep `CACHEBUSTER`).
- `--nocache_test_results` only when timing or flakiness is the point, never
  for "does it pass".
- `(Killed)` remote compiles (worker OOM): rerun the same command; no
  `bazel clean`.

## 4. Pick a buildable base and a defined config

- Before the first run, for every `--config=X` used:
  `grep -n "X" .bazelrc build_tools/rocm/*.bazelrc` in that checkout.
  `rocm_rbe_internal` only exists after openxla PR #54221; without it use
  `rocm_rbe_dev`. `rocm_rbe_dev` still pins the old private CA while Buildbarn
  serves a public certificate: if every action fails with `OpenSslEngine` after
  ~2 minutes, add `--tls_certificate=/etc/ssl/certs/ca-certificates.crt`.
- Base new work on the last ROCm nightly's commit (CI's remote cache is warm
  for it), not bare upstream HEAD, unless HEAD is the point. If the first
  failure is in repo fetch or patching (`CONTENT_DOES_NOT_MATCH_TARGET`, an
  LLVM integrate breaking `third_party/llvm/*.patch`), step back one commit
  instead of debugging it.

## 5. Processes and cleanup

- Kill by PID. Never `pkill -f <pattern>`: the pattern is in your own shell's
  command line too.
- Stopping a run: kill the driver script **and** its `bazel` client
  (`fuser <ob>/lock`); a killed driver leaves its client building. Leave the
  server up if more runs follow.
- Stopping a server: `$OB stop <worktree>`, not `bazel shutdown`, which with
  other startup options than the server's first starts a new server, and hangs
  while an orphaned client is attached.
- Long builds near the disk limit: run a guard next to them and stop the run
  below a floor, e.g.
  `while sleep 60; do [ $(df -k --output=avail / | tail -1) -gt $((30<<20)) ] || { kill <driver> <client>; break; }; done`.
- **At the end of the task**, stop the server of every worktree you created
  (`$OB stop <name>`) and report each output base (path, size). Do not leave
  idle servers running.
- Retiring a worktree needs the user's OK: `$OB delete <name>` (dry run),
  then `--yes`, then the git commands it prints (`git branch -D` only if the
  branch is not pushed or in a PR).

## 6. Report the cost

Every final report that involved Bazel states: output bases created or reused
(path, size), the remote cache hit rate (the `INFO: N processes: X remote
cache hit, ...` line), wall time, and what was stopped or deleted.
