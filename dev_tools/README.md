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

The ROCm tarball defaults to the checkout's
`third_party/gpus/rocm/rocm_redist.bzl`. Override it, or any other ROCm
setting, with `--repo_env=<VAR>=<value>`; the variables are documented in
`third_party/gpus/rocm_configure.bzl`.

### Parallel runs

Worktrees run in parallel, each with its own bazel output base and server.
One run per worktree: a second stops with `another run is using the XLA
checkout ...` (the lock, `_hlo_eval_rbe/.lock`, is shared with
`perf_tools/hlo_eval_tools/rbe_hlo_eval.sh`). On `rocm-jaxlib-v0.12.1` and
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

## `xla_env_check.sh` and `xla_env_setup.sh`

Check and prepare a machine for hermetic XLA/ROCm builds
(`--config=rocm_ci_hermetic`). Bazel downloads clang, the glibc 2.35 sysroot,
Python and the ROCm tarball, so the host needs only:

- x86_64 Linux with glibc 2.35 or newer (test binaries run on the host);
- `git`, `python3` (repository rules call it), `curl`, `tar`, `unzip`, and
  bazelisk as `bazel`;
- HTTPS access to github.com, mirror.bazel.build, storage.googleapis.com,
  bcr.bazel.build, files.pythonhosted.org and dev.repo.amd.com;
- disk, on each filesystem involved (checkout, Bazel output root, repository
  cache): about 1G for the clone and 0.5G per worktree; 45G per worktree's
  output base (the extracted ROCm tarball, 24G, and hermetic LLVM, 12G, are
  fetched into every output base, also for RBE runs); 30G for the
  repository cache, once per user. Local build outputs come on top: about 7G for
  a few test targets, far more for `//xla/...`. The check fails below one
  worktree's needs, and warns below that plus 100G;
- for GPU tests: the amdgpu kernel driver and read/write access to `/dev/kfd`
  and `/dev/dri/renderD*` (groups `render`, `video`). No ROCm install.

```bash
dev_tools/xla_env_check.sh --gpu --rbe                            # this machine
ssh <host> bash -s -- --gpu < dev_tools/xla_env_check.sh          # a remote host
ssh <host> bash -s < dev_tools/xla_env_setup.sh                   # fix user-level items
```

The check is read-only and prints `OK`, `WARN` or `FAIL` per item; it exits
non-zero on a `FAIL`. The setup makes user-level changes only, and repeated
runs change nothing more: bazelisk v1.31.0 as `~/.local/bin/bazel` (if there is
no `bazel`), a clone of ROCm/xla at `~/xla-dev-infra` on `rocm-dev-infra` with
remotes `rocm` and `upstream` (`--repo`, `--no-clone`). With `--disk-cache`, it
also adds a Bazel disk cache shared by all worktrees to `~/.bazelrc`, capped
at 50G (`--disk-cache=<GB>` sets the cap). It is off by default because it only
helps a new worktree's first local build. Root-level items
(driver, groups, packages) are left to the user.

## `remote_test.sh`

Runs `run_test.sh` on a remote host for the local checkout, uncommitted
changes included:

```bash
# From a local XLA checkout or worktree:
../../dev_tools/remote_test.sh --host gpu-box //xla/backends/gpu/autotuner:fission_backend_test
../../dev_tools/remote_test.sh --host gpu-box --config=rocm_rbe_internal //xla/...:a_test
../../dev_tools/remote_test.sh --host gpu-box          # sync only, print the remote worktree
```

1. Snapshot: HEAD plus tracked changes and untracked, not ignored files become
   a commit object, built in a copy of the index: the index, stash and branches
   are untouched. `bazel-*`, `_hlo_eval_rbe/` and `execution_log.binpb.zst` are
   left out.
2. `git push` over ssh to `refs/remote-test/<name>` in the host's
   `~/xla-dev-infra` (`--repo`): only objects the host lacks are sent.
3. On the host, `xla_checkout.sh <sha> <name>` moves `worktrees/<name>` to the
   snapshot. Only changed files are rewritten, and the Bazel output base stays
   warm. Then `run_test.sh --xla worktrees/<name> <args>` runs in a login
   shell.

`<name>` defaults to the local checkout's directory name (`--name`). The host
needs passwordless ssh and `xla_env_setup.sh`. Keep its `rocm-dev-infra`
current (`git pull --ff-only`) and its remotes fetched; a stale clone makes the
push carry upstream history.
