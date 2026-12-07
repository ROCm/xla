---
name: run-xla-tests
description: Run XLA unit tests the way ROCm CI does with dev_tools/run_test.sh, locally on this machine or on the ROCm RBE pools (Buildbarn, EngFlow; MI350 GPUs), for a checkout, worktree or git ref; pick the tests a change affects, run them, and read the failures. Use when asked which tests to run for an XLA change, to run XLA tests locally, on a local GPU or on RBE, or to check a branch against ROCm CI before pushing.
argument-hint: "[--xla <dir|ref>] [--config=rocm_rbe_internal|rocm_rbe_dev|rocm_rbe] [--config=ci_*] <bazel targets...>"
---

# Run XLA tests locally or on RBE

The script is `dev_tools/run_test.sh`, three directories up from this skill's
base directory. Call it `$S`. Its options, configs, ROCm settings and parallel
runs are documented in `dev_tools/README.md`; read it before the first run.

First, read the [bazel-hygiene](../bazel-hygiene/SKILL.md) skill: one
worktree and output base for all attempts (ask the user before reusing one you
did not create), check disk and that the `--config`s exist in the checkout,
and stop the servers you started at the end.

## Local or RBE

- Use what the user asked for. Otherwise use RBE (`--config=rocm_rbe_internal`,
  Buildbarn from the AMD network, no setup): a local run builds XLA on this
  machine, which takes hours when cold.
- Where the user's instructions forbid builds here, do not run locally; where
  they forbid bazel, do not run at all (RBE also starts a local bazel client).
  Hand over the command instead.
- For `--config=rocm_rbe_dev` or `--config=rocm_rbe`, check the backend's
  certificate files (listed in the README); if they are missing, stop and tell
  the user. If `rocm_rbe_internal` cannot reach Buildbarn, this machine is not
  on the AMD network; say so.
- A local GPU run tests this machine's GPU, not the CI's gfx950. Check the GPUs
  first (`rocminfo` or `amd-smi list`), and say which GPU it ran on. When
  several runs need GPUs at once, prefer RBE: local ones share the GPUs.

## Choose the tests

1. Find the change: the user's own commits in the checkout (`git log`,
   `git show --stat`); with a stale merge base, ignore the upstream files it
   drags in.
2. Direct tests: the `*_test` targets in the `BUILD` package of each changed
   file.
3. Dependent tests: grep `BUILD` files for the changed `cc_library` (for
   example `"//xla/backends/gpu/cost_model:coalescing_analysis"` or
   `":coalescing_analysis"`), then for its dependents, and take their tests.
   Stop at generic dependents (compiler, pipeline); CI covers those.
4. Drop tests that cannot see the change. For ROCm-only behavior (warp size
   64, gfx predicates), a test on a fixed CUDA device description
   (`TestGpuDeviceInfo::RTXA6000DeviceInfo()`, `H100SXMDeviceInfo()`, ...)
   does not change; one on `AMDMI210/MI300/MI350DeviceInfo()`, or on the real
   device (`GetDeviceDescription()`) of an AMD GPU, does. Keep unaffected ones
   only as cheap sanity checks, and say which is which.

## Pick the config

List the test targets: they run whatever their tags. Use a CI config
(`ci_rocm_cpu`, `ci_single_gpu`, `ci_multi_gpu`) only with patterns like
`//xla/...`, to run what that CI step runs. Targets tagged `cuda-only`,
`requires-gpu-nvidia`, `requires-gpu-sm*`, `no_oss`, `no_gpu` or `flaky` never
run here; leave them out and say so.

## Run

```bash
$S --xla <dir|ref> --config=rocm_rbe_internal //xla/pkg:a_test //xla/pkg:b_test
$S --xla <dir|ref> --config=rocm_rbe_internal --config=ci_single_gpu //xla/backends/gpu/...
```

- Useful extra arguments: `--keep_going` (the default stops at the first
  failure), `--test_filter=...`, `--nocache_test_results` (rerun a passing
  test), `--runs_per_test=N` (flakes), `--test_output=all`.
- Start it in the background and wait for the notification; do not poll. Do
  not edit the script or the tested sources while it runs.
- A second run in the same checkout fails with "another run is using the XLA
  checkout"; wait for the first. Other worktrees can run at the same time.
- If the checkout's `rocm_ci.yml` pins a different `ROCM_DISTRO_URL` or docker
  image than its `rocm_configure.bzl` defaults (older branches), pass the pins
  with `--repo_env` (`ROCM_DISTRO_URL`, `ROCM_DISTRO_HASH`,
  `TF_ROCM_RBE_DOCKER_IMAGE`) and say so in the report.

## Read the result

- The first line names the checkout, commit (`-dirty` if uncommitted
  changes), CI config (or listed targets), backend, and the ROCm tarball
  (`rocm_redist.bzl default` or the `--repo_env` override): check they are what
  you meant.
- Failing tests' logs are printed inline; on RBE the invocation link has all
  logs.
- A failure that also happens on the base revision is not caused by the
  change: rerun that test with `--xla <base ref>` before blaming it.
- RBE: `lost inputs with digests` means the remote cache evicted outputs;
  rerun, and if it persists add `--noremote_accept_cached`. TLS errors with
  `rocm_rbe_dev` or `rocm_rbe` mean missing or stale certificates. A long
  `Waiting for build events upload` after the result is the BES endpoint; the
  result is final, and `--bes_upload_mode=fully_async` avoids the wait.
- Local: a GPU test failing with no device or HIP errors at startup means this
  machine lacks a usable GPU for that test; rerun on RBE.

## Report

Where it ran (local and which GPU, or the RBE backend), checkout and commit,
targets run with pass/fail, targets left out (never run on ROCm) and why, and
for each failure the failing case, the relevant log lines and whether it
reproduces on the base revision.
