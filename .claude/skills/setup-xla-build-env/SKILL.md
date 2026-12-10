---
name: setup-xla-build-env
description: Set up this machine or a remote host reachable by passwordless ssh to build and test XLA with the hermetic toolchain and hermetic ROCm (--config=rocm_ci_hermetic) - check prerequisites, install bazelisk and the xla-dev-infra checkout, smoke-test the build - and then develop locally while building and testing the changes on that host with dev_tools/remote_test.sh. Use when asked to prepare, check or fix a machine or host for XLA builds, or to build/test local XLA changes on a remote machine.
argument-hint: "[local | <ssh host>] [--gpu] [--rbe]"
---

# Set up a machine for XLA builds, and test on it remotely

The scripts are in `dev_tools/`, three directories up from this skill's base
directory; call that directory `$D`. `dev_tools/README.md` documents them;
read it first.

| Script | Does |
|--------|------|
| `$D/xla_env_check.sh` | Read-only check of a host; `OK`/`WARN`/`FAIL` per item |
| `$D/xla_env_setup.sh` | User-level setup: bazelisk, the checkout, an opt-in shared disk cache |
| `$D/remote_test.sh` | Snapshot the local checkout, push it to the host, run `run_test.sh` there |

Only hermetic builds are in scope: Bazel downloads clang, the glibc 2.35
sysroot, Python and the ROCm tarball. The host needs no ROCm or compiler
install. Other configs (`rocm_clang_local`, a system `ROCM_PATH`) are out of
scope; say so if asked.

## 1. Target and access

- The target is `local` or an ssh host (an alias from `~/.ssh/config` or
  `user@host`). Ask if not given.
- Remote: check `ssh -o BatchMode=yes <host> true`. If it fails, stop: the user
  must set up key-based login. Never handle passwords or passphrases, and do
  not edit `~/.ssh`.
- Ask whether GPU tests should run on the target (`--gpu`) and whether it should
  reach RBE (`--rbe`), unless the request makes it clear.

## 2. Check

```bash
$D/xla_env_check.sh [--gpu] [--rbe]                                      # local
ssh -o BatchMode=yes <host> bash -s -- [--gpu] [--rbe] < $D/xla_env_check.sh  # remote
```

`FAIL` blocks builds; `WARN` is advice (resources, sandbox, RBE). The glibc
check matters: test binaries link against the hermetic glibc 2.35 sysroot and
run on the host. The disk check sums, per filesystem, what is still missing:
the clone, a worktree, its output base (45G) and the shared repository cache
(30G). It fails below that and warns below that plus 100G. A disk `FAIL` is
for the user to fix (free space, or `startup --output_user_root=` on a larger
disk in `~/.bazelrc`); do not delete caches or output bases yourself.

## 3. Fix

- User-level items (no bazel, no checkout): run `xla_env_setup.sh` the same way
  (`ssh ... bash -s -- [opts] < $D/xla_env_setup.sh`). It installs bazelisk
  v1.31.0 (sha256-checked) as `~/.local/bin/bazel` if there is no `bazel`,
  clones ROCm/xla at `~/xla-dev-infra` on `rocm-dev-infra` with remotes `rocm`
  and `upstream`. Pass `--disk-cache` only if the user asks for one: it
  appends a shared Bazel disk cache (50G cap) to `~/.bazelrc`.
- Root-level items: never run `sudo`. Give the user the commands, for example
  `sudo usermod -aG render,video $USER` (then log in again), installing
  `amdgpu-dkms`, or `sudo apt install git python3 curl unzip`. If glibc is older
  than 2.35, the host cannot run hermetic test binaries; say so and stop.
- Rerun the check until there is no `FAIL`.

## 4. Smoke test

On the target, from its `~/xla-dev-infra`:

```bash
dev_tools/run_test.sh --xla rocm/main //xla/stream_executor/rocm:rocm_version_parser_test
dev_tools/run_test.sh --xla rocm/main //xla/stream_executor/rocm:rocm_platform_test   # --gpu only
dev_tools/run_test.sh --xla rocm/main --config=rocm_rbe_internal \
  //xla/stream_executor/rocm:rocm_platform_test                                  # --rbe only
```

The first one compiles with the hermetic clang against the hermetic ROCm
headers; it is a cold fetch (several GB, ROCm tarball included) plus a short
build. The second one runs on the target's GPU. The third one needs a checkout
whose `rocm_xla.bazelrc` defines `rocm_rbe_internal` (openxla/xla#54221, not on
`main` as of 2026-12-04); otherwise use `rocm_rbe_dev` with its certificates
or a ref that has it. Run them in the background and
wait. On a remote target, wrap each one in `ssh -o BatchMode=yes <host> 'bash
-lc "cd xla-dev-infra && ..."'`. On failure, read the error before retrying:
download errors are network or proxy problems (`HTTPS_PROXY` must reach the
Bazel server too); `linux-sandbox` errors point to the sandbox `WARN`.

## 5. Develop locally, build and test remotely

From a local XLA checkout or worktree:

```bash
$D/remote_test.sh --host <host> //xla/pkg:a_test                       # remote GPU / CPU
$D/remote_test.sh --host <host> --config=rocm_rbe_internal //xla/pkg:a_test
$D/remote_test.sh --host <host>                                        # sync only
```

- It snapshots HEAD plus all uncommitted and untracked, not ignored files into a
  commit object, without touching the index, the stash or any branch. It pushes
  that commit to `refs/remote-test/<name>` on the host, moves the host's
  `worktrees/<name>` to it, and runs `dev_tools/run_test.sh --xla` there. All
  `run_test.sh` arguments work; `run-xla-tests` says which tests to choose.
- `<name>` defaults to the local checkout's directory name, so each local
  worktree has one remote worktree whose Bazel output base stays warm.
- The first line on the host names the remote worktree and snapshot SHA. Logs
  stay on the host: `ssh <host> cat <worktree>/bazel-testlogs/<pkg>/<test>/test.log`.
- Gitignored files are not synced. The host runs its own `rocm-dev-infra`
  scripts; update them with `ssh <host> git -C xla-dev-infra pull --ff-only`.
- A second run on the same remote worktree stops with `a run is using ...`;
  pass another `--name` to run in parallel.

## Report

Target and what it has (OS/glibc, CPUs/RAM/disk, GPUs and gfx, RBE reach), what
the setup changed, root-level actions left to the user, smoke-test results,
and the `remote_test.sh` command for the user's next change.
