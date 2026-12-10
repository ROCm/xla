---
name: gpu-debugging
description: ROCm GPU debugging techniques for a failing or hanging XLA Bazel test - reading crash output already in the test log, triggering the ROCR Debug Agent for hangs, narrowing with targeted VLOG instrumentation, and disassembling generated kernels for GPU-codegen bugs. rocgdb/gdb attach is prohibited (see below). Read and followed by analyze-and-propose-fix, respond-to-mention, and respond-to-issue once the error signature points at one of these causes - not meant to be invoked standalone.
---

# ROCm debugging techniques

<!-- used by: analyze-and-propose-fix, respond-to-mention, respond-to-issue (once the error signature points here) -->

Assumes you're on the `build-only-xla` host with a `rocmless` container
running, named `CONTAINER_NAME` - substitute that literal value everywhere
below, never a fixed name (see `rocm-build-safety`'s own note on why).
Optional, reach for these only once you know (from the error signature)
which technique applies. Not meant to run standalone; read and follow it
from the task skill that pointed you here. Every invocation below still
follows the `rocm-build-safety` skill (container wrapping, RBE flags,
single-target narrowing) on top of what's shown here.

**`rocgdb`/`gdb` attach is prohibited here.** `rocm-build-safety` requires
`--strategy=TestRunner=remote,local` on every invocation, because this host
has no GPU - so every GPU test action always executes on a remote RBE worker
from the pool, never locally. On these RBE nodes specifically, attaching
`rocgdb`/`gdb` to a GPU process has caused the AMD GPU driver itself to hang
permanently - not the test, the driver - in a state that survives `SIGKILL`
and leaves the node needing a reset. This is a property of RBE's
virtualization layer; it hasn't been seen on regular (non-RBE) nodes. Don't
attach a debugger here, full stop - use the tracing/non-blocking techniques
below instead, which don't attach to the process at all.

**`--run_under`**: Bazel's `--run_under` flag accepts either a build-target
label (this repo's own `//build_tools/rocm:parallel_gpu_execute` and
`//build_tools/rocm:sanitizer_wrapper_parallel_gpu_execute`, which is what
the nightly/sanitizer CI itself already runs tests under) **or a plain
command/path string**, which Bazel prepends to the test binary's argv.

With `--strategy=TestRunner=remote,local` in play, the test executes inside
a remote RBE worker's sandbox, which contains only this action's declared
Bazel inputs - **a loose script on this host's `/tmp` is not visible there**
and `--run_under=/tmp/...` will silently do nothing useful remotely. Write
any ad hoc wrapper as a real Bazel target instead, in a throwaway package
inside the checkout - delete it before finishing, same as any other scratch
file.

**Crash / assertion failure** - don't attach a debugger (prohibited, see
above). Read the failing step's own test log instead
(`bazel-testlogs/<package>/<target>/test.log`, or the raw log you already
fetched in the calling skill's Step 1) - a `CHECK`/`LOG(FATAL)` failure and
most signals (SIGSEGV, SIGABRT) already print the failing message and, where
the binary links abseil's failure-signal handler, a host-side stack trace on
the way down, with no debugger needed. If the log doesn't have enough detail
to point at a cause, narrow with the VLOG technique below instead of trying
to reproduce under a debugger.

**Hang** (process never exits, so there's no crash output to read) - trigger
the **ROCR Debug Agent** instead of attaching a debugger. It loads into the
process itself (via an env var) and dumps every AMD GPU wavefront's state
on demand via `SIGQUIT` - an in-process signal handler, not an external
debugger attach, so it doesn't trigger the driver hang above (see
`debug_tools/README.md`'s Hang investigation section). Set the env var as a
`--test_env` on the same invocation (visible to the remote worker, unlike a
loose host script), and launch/signal/wait from a scratch wrapper target:

```bash
mkdir -p debug_tools/claude_scratch
cat > debug_tools/claude_scratch/BUILD <<'EOF'
sh_binary(
    name = "hang_wrapper",
    srcs = ["hang_wrapper.sh"],
)
EOF
cat > debug_tools/claude_scratch/hang_wrapper.sh <<'EOF'
#!/usr/bin/env bash
"$@" &
pid=$!
sleep 60   # tune to when the hang is expected to have occurred
kill -s SIGQUIT "$pid"
sleep 5   # give the agent a moment to flush the dump
kill -9 "$pid" 2>/dev/null   # SIGQUIT only dumps state and lets it keep running - still hung otherwise
wait "$pid" 2>/dev/null
EOF
chmod +x debug_tools/claude_scratch/hang_wrapper.sh
docker exec CONTAINER_NAME \
  build_tools/rocm/run_xla_ci_build.sh <...same flags as the failing step...> \
  --strategy=TestRunner=remote,local \
  --test_env=HSA_TOOLS_LIB=librocm-debug-agent.so.2 \
  --run_under=//debug_tools/claude_scratch:hang_wrapper \
  -- //path/to:failing_target
```

The dump goes to the process's own stderr, so it shows up in the test log
like any other output - no separate retrieval step needed. If
`librocm-debug-agent.so.2` isn't already on the remote worker's library
path, it needs to ship as a declared Bazel `data` dependency of the wrapper
target (same reasoning as `--run_under` above: anything not declared to
Bazel is invisible on the remote worker).

**Narrowing where in the pipeline it diverges** - targeted VLOG
instrumentation via `--test_env=TF_CPP_VMODULE="autotuner=2,config_assigner=2,
config_runner=2,codegen_orchestrator=2,hipblaslt=2,triton=2,
fission_backend=2"` (adjust the module list to the subsystem implicated by
the error signature).

**GPU-codegen bugs** (wrong result, miscompiled kernel) - disassemble the
generated kernel and look for structural issues (missing barriers, bad
instruction scheduling):

```bash
find bazel-testlogs -name '*.hsaco' -path '*<failing_target>*'
objdump -d <path-to.hsaco>
```
