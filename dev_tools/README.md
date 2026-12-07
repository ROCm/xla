# Dev Tools

Day-to-day developer scripts for working on XLA with ROCm.

## `run_test.sh`

Runs `bazel test` the way ROCm CI does, through the checkout's
`build_tools/rocm/run_xla_ci_build.sh`: on this machine by default, or on the
ROCm RBE pools with a backend config.

```bash
# From an XLA checkout or worktree, on this machine:
../../dev_tools/run_test.sh //xla/backends/gpu/cost_model:coalescing_analysis_test

# On Buildbarn RBE, a GPU test:
../../dev_tools/run_test.sh --config=rocm_rbe_internal //xla/backends/gpu/autotuner:fission_backend_test

# From this repo's root, for a git ref, the deviceless tests of a package:
dev_tools/run_test.sh --xla rocm/main --config=rocm_rbe_internal --config=ci_rocm_cpu //xla/backends/gpu/cost_model/...
```

`--xla` selects the checkout: a directory, used as is, or a git ref, tested in
the worktree [`xla_checkout.sh`](#xla_checkoutsh) creates or reuses for it.
Without it, the current directory, which must be the root of an XLA checkout.
All other arguments go to `bazel test` after the script's own, so they override
them (`--keep_going`, `--test_filter=...`, `--jobs=N`).

Listed targets run whatever their tags, except the ones ROCm never runs
(`cuda-only`, `no_oss`, ...). With a pattern like `//xla/...`, add a CI config
to run what that CI step runs:

| Config | Tests |
|--------|-------|
| `--config=ci_rocm_cpu` | deviceless tests tagged `gpu`, as CI's `rocm_cpu` step |
| `--config=ci_single_gpu` | single-GPU tests |
| `--config=ci_multi_gpu` | multi-GPU tests |

Deviceless tests without the `gpu` tag are in none of these sets. To run all of
them, replace the filters:

```bash
F="$(build_tools/rocm/rocm_tag_filters.sh),-gpu,-requires-gpu-rocm,-requires-gpu-amd,-multi_gpu,-flaky"
../../dev_tools/run_test.sh --config=rocm_rbe_internal //xla/... --build_tag_filters="$F" --test_tag_filters="$F"
```

One backend config, or none, selects where it runs:

- None: on this machine. A cold XLA build takes hours; GPU tests use its GPUs
  (four for `ci_multi_gpu`). Only the amdgpu driver is needed; the ROCm
  tarball is hermetic.
- `--config=rocm_rbe_internal`: Buildbarn, from the AMD network. Needs no
  setup: a Bazel credential helper fetches short-lived tokens.
- `--config=rocm_rbe_dev`: Buildbarn with client certificates. Needs
  `/data/bb-rbe-client.crt`, `/data/bb-rbe-client.key` and
  `/data/bb-rbe-ca.crt`.
- `--config=rocm_rbe`: EngFlow. Needs `/data/temp-rbe-cert.crt` and `.key`.

`--config=rocm_rbe_dynamic` can be added to any backend, as CI does.

On RBE the script adds the `DOCKER_CACHEBUSTER` and `DOCKER_HOST_CACHEBUSTER`
action envs that CI gets from its image's `/etc/bazel.bazelrc`, so actions hit
CI's remote cache. If the CI image changes, update them from a nightly's
`xla-bep-*` artifact (grep `CACHEBUSTER`).

The ROCm tarball defaults to the checkout's
`third_party/gpus/rocm/rocm_redist.bzl`. Override it, or any other ROCm
setting, with `--repo_env=<VAR>=<value>`; the variables are documented in
`third_party/gpus/rocm_configure.bzl`.

### Parallel runs

Worktrees run in parallel, each with its own bazel output base and server.
One run per worktree: a second stops with `another run is using the XLA
checkout ...` (the lock, `_hlo_eval_rbe/.lock`, and the output base are
shared with `perf_tools/hlo_eval_tools/rbe_hlo_eval.sh`). On `rocm-jaxlib-v0.12.1` and
older, run `bazel clean --expunge` after the ROCm tarball changes.

## `xla_checkout.sh`

Creates or reuses a worktree of this repo for an XLA ref and prints its path.

```bash
dev_tools/xla_checkout.sh <user>/my-fix        # worktrees/my-fix, on branch <user>/my-fix
dev_tools/xla_checkout.sh rocm/main            # worktrees/rocm-main, detached at rocm/main
dev_tools/xla_checkout.sh <sha> bisect-good    # worktrees/bisect-good, detached at <sha>
```

A local branch gets `worktrees/<last part of its name>` on the branch. A remote
ref (fetched first), tag or SHA gets `worktrees/<ref with / replaced by ->`,
detached. A second argument sets the name. An existing worktree is reused: one
on a branch is never moved; a detached one is moved to the new commit unless it
has local changes or a run is using it.

## `bazel_output_bases.sh`

Lists, stops and deletes Bazel output bases (40-70 GB each) by the worktree
that uses them. See the `bazel-hygiene` skill for when to reuse, stop or delete
one.

```bash
dev_tools/bazel_output_bases.sh list --no-size        # instant; without --no-size, du takes minutes
dev_tools/bazel_output_bases.sh stop rocm-test-sharding
dev_tools/bazel_output_bases.sh delete rocm-test-sharding        # dry run: what it would delete
dev_tools/bazel_output_bases.sh delete rocm-test-sharding --yes
```

`list` shows each base under `~/.cache/bazel` (the default
`_bazel_$USER/<md5>` ones, and any other there) with its
size, last use, server (`up:<pid>`, `busy` while a client or a
`run_test.sh`/`rbe_hlo_eval.sh` run holds its lock) and the last workspace
that used it (from its `DO_NOT_BUILD_HERE`; `(gone)` if deleted). Sizes skip
bases with a live server.

`stop` and `delete` take a worktree name, a workspace path, or an output base
name. `stop` kills the server by PID, without `bazel shutdown`, which with
other startup options would start a new server. Both refuse while the base is
in use. `delete --yes` stops the server, deletes the base, prints the space
freed and the git commands to remove the worktree.
`BAZEL_CACHE_ROOT` overrides `~/.cache/bazel`.
