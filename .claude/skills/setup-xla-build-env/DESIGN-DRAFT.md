# DRAFT: develop locally, build and test remotely (review notes, delete before merge)

## Chosen: git snapshot + push + warm remote worktree (`remote_test.sh`)

The local tree, dirty or not, becomes a commit object (temporary index copy,
`write-tree`, `commit-tree`). It is pushed over ssh to a private ref, and the
host's per-name worktree is checked out at it. Then `run_test.sh` runs there.

- Exact and reproducible: every run has a SHA; `run_test.sh` prints it, and the
  same SHA can be rerun on RBE or another host.
- Incremental: git sends only new objects and checkout rewrites only changed
  files, so Bazel rebuilds only what changed. Measured: snapshotting a clean
  XLA tree takes 0.06 s, because the copied index keeps the stat cache.
- No new tools: git and ssh only, and it reuses `xla_checkout.sh`
  (per-name worktree, run lock, refuses to clobber local edits) and
  `run_test.sh` unchanged.
- Safe for the local repo: no WIP commits on branches, no stash (shared with
  other sessions), index untouched.

## Rejected

- **rsync of the working tree**: just as incremental and simpler for dirty
  trees, but the host gets no SHA (`-dirty` of an unknown base). Excludes
  must be maintained by hand, and `--delete` on a wrong path is dangerous.
  It stays the fallback if git push to the host is impossible.
- **sshfs / NFS mount** (either way): Bazel on a network FS is slow (stat
  storms), and inotify does not work there.
- **Continuous sync (mutagen, unison)**: an extra daemon on both ends, and
  races with a running build. The snapshot runs at test time, so the build
  sees one consistent state.
- **Local Bazel client + remote host as executor/cache**: needs a
  Buildbarn/bazel-remote deployment on the host, and analysis still runs on
  the laptop. RBE (`--config=rocm_rbe_*`) from the local machine already
  covers the "laptop drives a farm" case, and `run_test.sh` supports it.

## Open questions for review

1. The remote layout copies the local one (a clone of ROCm/xla on
   `rocm-dev-infra`, worktrees under `worktrees/`). Is a plain XLA clone with
   the scripts copied over preferred instead?
2. A full clone (several GB) or `--filter=blob:none` (fast clone, blobs fetched
   lazily on checkout, needs GitHub reach at every checkout)?
3. Fetch logs back automatically (`rsync` of failed tests' `test.log` into a
   local directory), or leave them on the host?
4. Keep the host's `rocm-dev-infra` in sync automatically on each
   `remote_test.sh` run, or leave it manual as now?

Decided: no `compile_commands.json` / IDE support. The disk cache is opt-in
(`--disk-cache`, 50G cap), not on by default.

## Not verified yet

- The disk block of `xla_env_check.sh` was run on its own here (OK, 198G free;
  the existing repository cache was counted as present). The fresh-user and
  split-filesystem paths were not run.
- The rest of `xla_env_check.sh`, and `xla_env_setup.sh`, have not been run: the sandbox
  here blocked executing them. They pass `bash -n`.
- `remote_test.sh` push and remote steps are untested: no ssh host was
  available. The snapshot step was tested on two worktrees: a clean one
  (snapshot == HEAD, run outputs excluded) and a dirty one (untracked files
  included, `git status` unchanged).
