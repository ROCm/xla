---
name: rocm-build-safety
description: Mandatory container, RBE, and target-narrowing rules for every Bazel/run_xla_ci_build.sh invocation on the ROCm nightly-CI debug runner - wrap in docker exec CONTAINER_NAME, add --strategy=TestRunner=remote,local, narrow to the specific target(s), override the EngFlow hostname for rocm_rbe, and clean up scratch files afterward. Read and followed by analyze-and-propose-fix, respond-to-mention, and respond-to-issue before any build/test command. Not meant to be invoked standalone.
---

# ROCm build/test safety rules

<!-- used by: analyze-and-propose-fix, respond-to-mention, respond-to-issue (before any build/test command) -->

Assumes you're on the bare `build-only-xla` host, debugging via the
calling skill - every Bazel/`run_xla_ci_build.sh` invocation it runs,
anywhere, follows these rules. Not meant to run standalone; read and follow
it from the task skill that pointed you here.

- **The calling skill runs on the bare `build-only-xla` host, not inside any
  container.** A `rocmless` container is already running as a sidecar (the
  workflow started it, under a name unique to this run - `CONTAINER_NAME`,
  given at the top of your prompt; **substitute that literal value, never
  the fixed name `rocmless-debug`** - `build-only-xla` is a persistent,
  shared runner, and two jobs racing on the same hardcoded name would let
  one job's cleanup kill another job's live container mid-build, confirmed
  as a real risk in production, ROCm/xla#1720) for the ROCm/Bazel
  toolchain - every `build_tools/rocm/run_xla_ci_build.sh`/plain `bazel`
  command you run **must** be wrapped: `docker exec CONTAINER_NAME
  <command>`. Everything else - `git`, `gh`, `gdb` (only ever against a
  host-built, non-GPU binary - this runner has no GPU at all), reading/writing
  files (BUILD files, scratch wrapper scripts, reading `bazel-testlogs`
  output) - runs directly on the host; the workspace is bind-mounted into the
  container at the identical path, so files created either way are visible
  on both sides with no extra copying.
- This runner (`build-only-xla`) has no local GPU - it's a network-access
  node, not a GPU node. Every Bazel/`run_xla_ci_build.sh` invocation you run
  **must** include `--strategy=TestRunner=remote,local`, so GPU test
  actions execute on a remote RBE worker from the GPU pool instead of
  trying (and failing) to run on this machine; `local` is kept only as a
  fallback for actions that don't need a GPU. Omitting this flag means your
  test actions will not run at all.
- **Never build or test the full `//xla/...` sweep.** Always replace that
  target list with just the specific target(s) the task actually concerns
  (or, for a test binary, `--test_filter=`/`--test_arg=--gtest_filter=`
  narrowed to the one test case) - never the whole tree. This applies even
  when reproducing an original CI command: match the flags verbatim, but
  always swap the target list for the specific target(s) you're working
  on. A task narrow enough to concern only one target (e.g. debugging one
  failing test) still builds/tests exactly that one target, never more.
- **If the command used `--config=rocm_rbe`, keep using it, but override
  the EngFlow hostname** to strip the `internal.` prefix - add these four
  flags *after* `--config=rocm_rbe` on the command line (Bazel's
  single-valued flags take the last occurrence, so these override just the
  hostname and leave everything else `rocm_rbe` sets - certs, platform,
  spawn strategy - untouched):
  ```
  --remote_cache="grpcs://actinolite.cluster.engflow.com"
  --remote_executor="grpcs://actinolite.cluster.engflow.com"
  --bes_backend="grpcs://actinolite.cluster.engflow.com"
  --bes_results_url="https://actinolite.cluster.engflow.com/invocation/"
  ```
  `internal.actinolite.cluster.engflow.com` is not reachable from this debug
  runner (confirmed: `Connection timed out:
  internal.actinolite.cluster.engflow.com:443`, before running anything -
  tells you nothing about the failure you're debugging); the same cluster
  without the `internal.` prefix is. If the command used
  `--config=rocm_rbe_dev` instead (Buildbarn), leave it alone - this
  override only applies to `rocm_rbe`. See
  `build_tools/rocm/rocm_xla.bazelrc` in `openxla/xla` for the full set of
  flags each config defines, if you need to double check what else a
  config touches.
- **Clean up any scratch files before capturing your fix as a patch, not
  merely "by the end" of your own run.** Nothing from a debugging session
  is meant to be committed, and `build_tools/rocm/capture_fix_patch.sh`
  only ever excludes one specific, known path
  (`debug_tools/claude_scratch/`) automatically - anything else you create
  ad hoc (a loose top-level script, an extra build output sitting outside
  that directory) looks exactly like a real new file to that script, and
  would get folded straight into the patch a downstream job then actually
  applies (confirmed as a real risk in review, ROCm/xla#1720). Run
  `rm -rf debug_tools/claude_scratch` (and remove anything else you
  created outside it) immediately before the capture step - never defer
  this to "whenever you finish". `/tmp/gdb_*` doesn't need this: it's
  outside the git working tree entirely, so it was never at risk of being
  captured, but clean it up anyway as ordinary hygiene.
