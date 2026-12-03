# debug_tools

This directory hosts debugging utilities used when triaging issues while running Maxtext-TE/JAX/TF workloads on AMD GPUs (ROCm)

## Table of Contents

- [1. Tutorial: debug symbols for production JAX/XLA/TF/XSE builds](#1-tutorial-debug-symbols-for-production-jaxxlatfxse-builds)
  - [1.1. Build with debug info and a build ID](#11-build-with-debug-info-and-a-build-id)
  - [1.2. Split the debug info out of the wheels and binaries](#12-split-the-debug-info-out-of-the-wheels-and-binaries)
  - [1.3. Collect crash data in production](#13-collect-crash-data-in-production)
  - [1.4. Analyze a core with the debug files](#14-analyze-a-core-with-the-debug-files)
- [2. Hang investigation](#2-hang-investigation)
- [3. NaN / numerical-correctness investigation](#3-nan--numerical-correctness-investigation)

## 1. Tutorial: debug symbols for production JAX/XLA/TF/XSE builds

Optimized builds can carry full debug info for their host code at no runtime
cost. The usual setup for large C++ services is to build optimized with debug
info, ship stripped binaries, and keep the debug info elsewhere, matched to
each binary by its build ID. When a job crashes, you collect a core dump from
the stripped binaries and add the debug info only on the machine where you
analyze it.

![Extracting and stripping a JAX/XLA/TF/XSE binary into a stripped binary for production and a .debug file for the symbol store](img/debug-symbols-split.svg)

### 1.1. Build with debug info and a build ID

For JAX, start from the
[debug-symbol build](../README.md#building-jaxxla-jaxlibpluginpjrt-with-debug-symbols)
in the top-level README. The first two options below come from there; the third
gives each library a GNU build ID, which the later steps use to match libraries
to their debug files:

```bash
  --bazel_options=--config=debug_symbols \
  '--bazel_options=--per_file_copt=xla/backends/gpu|xla/service/gpu|xla/stream_executor|jaxlib/@-g' \
  --bazel_options=--linkopt=-Wl,--build-id=sha1 \
```

For TF, add these options to the
`bazel build ... //tensorflow/tools/pip_package:wheel` command, such as the one
in
[`ci/official/wheel.sh`](https://github.com/ROCm/tensorflow-upstream/blob/develop-upstream/ci/official/wheel.sh)
with the ROCm settings from `ci/official/envs/linux_x86_rocm`:

```bash
  '--per_file_copt=tensorflow/,xla/,-tensorflow/core/kernels@-g' \
  --linkopt=-Wl,--build-id=sha1 \
```

For XSE, add these options to the `bazel build -c opt ...
//runtime/serving/gcp/server:xla_serving_main_gpu` command from XSE's
[installation docs](https://github.com/openxla/xla-serving/blob/main/docs/installation.md),
and to its native wheel targets if you ship them. The ROCm build,
`--config=rocm`, comes from
[openxla/xla-serving#776](https://github.com/openxla/xla-serving/pull/776),
which is open at the time of writing:

```bash
  '--per_file_copt=^runtime/|^data/|xla/pjrt|xla/python|xla/backends/gpu|xla/service/gpu|xla/stream_executor@-g' \
  --linkopt=-Wl,--build-id=sha1 \
```

- TF builds with `-c opt` by default, so this stays an optimized build.
  The pattern follows TF's own `dbg` config, which leaves out
  `tensorflow/core/kernels` because full debug info for every kernel makes the
  library too big to link
  ([tensorflow#48919](https://github.com/tensorflow/tensorflow/issues/48919)).
  The comment next to that config in TF's `.bazelrc` shows how to add back a
  single kernel. Bazel matches these patterns against target labels as well as
  file paths, and a trailing slash in the exclusion would miss the label
  `//tensorflow/core/kernels:...`.
- Most of TF's native code, and so most of its debug info, is in
  `libtensorflow_cc.so.2` (about 1 GB in a TF 2.21 ROCm wheel) and
  `libtensorflow_framework.so.2`. TF turns pywrap rules on by default, and with
  them the wheel builds both libraries through
  `//tensorflow/python:_pywrap_tensorflow`. The standalone
  `//tensorflow:libtensorflow_cc.so` and
  `//tensorflow:libtensorflow_framework.so` targets only exist with
  `--repo_env=USE_PYWRAP_RULES=False`.
- XSE's own C++ code is under `runtime/` and `data/`. XSE is the main
  repository, so its paths start there, and the `^` anchors keep the pattern
  from matching same-named directories in other repositories.
- The hermetic toolchain, which the JAX build, TF's ROCm CI
  (`--config=rocm_ci_hermetic`), and XSE's `--config=rocm` use, links with LLD
  and adds no build ID by default, so current `xla_rocm_plugin.so` builds have
  none. TF builds with the system clang toolchain already carry an MD5 build
  ID; `readelf -n` shows it.
- The wider patterns also compile the HIP kernels under `xla/stream_executor`
  and `xla/backends/gpu`, and for JAX under `jaxlib/`, with `-g`, so benchmark
  the build before shipping it.

### 1.2. Split the debug info out of the wheels and binaries

If wheel and image size don't matter, you can deploy the debug wheels and binaries as they are. 
- Debug info will not slow them down: `-g` doesn't change the generated code, and the `.debug_*` sections sit outside the `LOAD` segments, so the loader never maps them into memory (`readelf -lW` shows the mapping). 
- It only costs file size, build and link time, and image size.

Otherwise, <strong>unpack them, move each library's debug info into a store keyed
by build ID, and repack.</strong> 
The [figure above](#1-tutorial-debug-symbols-for-production-jaxxlatfxse-builds)
shows how each binary is split.

Set `WHEELS` to the wheels to split:
`dist/jaxlib-*.whl dist/jax_rocm10_*.whl` for JAX,
`bazel-bin/tensorflow/tools/pip_package/wheel_house/*.whl` for TF, or
`bazel-bin/runtime/python/xla_saved_model_runner-*.whl bazel-bin/data/xla_serving_data-*.whl`
for XSE's native wheels. The rocmless image also needs `pip install wheel`.

```bash
split_debug() {
  objcopy --only-keep-debug "$1" "$1.debug"
  strip --strip-debug "$1"
  objcopy --add-gnu-debuglink="$1.debug" "$1"
  id=$(readelf -n "$1" | sed -n 's/.*Build ID: //p')
  : "${id:?no build ID in $1}"
  mkdir -p "symbols/.build-id/${id:0:2}"
  mv "$1.debug" "symbols/.build-id/${id:0:2}/${id:2}.debug"
}
mkdir -p unpacked stripped symbols
for whl in $WHEELS; do
  python3 -m wheel unpack "$whl" -d unpacked
done
for so in $(find unpacked -name '*.so' -o -name '*.so.[0-9]*'); do
  split_debug "$so"
done
for dir in unpacked/*/; do
  python3 -m wheel pack "$dir" -d stripped
done
```

For XSE, split the server binary too. Bazel's outputs are read-only and
`strip` can't modify a read-only file, so work on a writable copy:

```bash
cp bazel-bin/runtime/serving/gcp/server/xla_serving_main_gpu stripped/
chmod u+w stripped/xla_serving_main_gpu
split_debug stripped/xla_serving_main_gpu
```

XSE's Bazel image targets, such as `xla_serving_image_gpu`, package the
unstripped binary, so either ship that image as it is or build your own image
around the stripped copy.

- The `find` pattern also catches versioned libraries such as
  `libtensorflow_cc.so.2`. `split_debug` stops with `no build ID in ...` at a
  binary without a build ID. Identical libraries, like a pair in TF's
  `lite/python`, share one debug file.
- Deploy what's in `stripped/`: the repacked wheels, which keep their original
  names, and for XSE the server binary. For JAX, add the pure-Python `jax`
  wheel from `dist/`.
- `strip --strip-debug` keeps the symbol table, so crash stacks still name
  functions when the debug files aren't around. `--strip-all` would remove it.
- Archive `symbols/` with what you need to find the sources again: the source
  commits, the TheRock version, and the Bazel options of the build, such as the
  `.jax_configure.bazelrc` that JAX's `build/build.py` writes. Keep the debug
  files of the build you ship; a rebuild of the same commits isn't guaranteed
  to match.

### 1.3. Collect crash data in production

A segfault, or a `CHECK` failure in XLA, TF, or XSE (which aborts), leaves a
core dump if the host collects one. Errors raised as Python exceptions, such as
JAX's `XlaRuntimeError` or TF's `tf.errors` exceptions, don't kill the
process and leave no core; reproduce those under `rocgdb` instead.

The host's `/proc/sys/kernel/core_pattern` decides where cores go, not the
container:

- With `|/lib/systemd/systemd-coredump ...`, systemd-coredump on the host
  collects the cores of every container, whatever `ulimit -c` says inside it.
  Fetch one on the host with `sudo coredumpctl list` and
  `sudo coredumpctl dump <PID> --output=core.dump`. systemd 249, the Ubuntu
  22.04 version, limits cores to 2 GB by default, which a large JAX process can
  exceed. Check the limits with
  `systemd-analyze cat-config systemd/coredump.conf` and raise
  `ProcessSizeMax` and `ExternalSizeMax` in a drop-in such as
  `/etc/systemd/coredump.conf.d/jax.conf`.
- With a file path, the kernel writes the core inside the container, limited
  by `ulimit -c`. Start the container with `--ulimit core=-1` so that limit
  isn't 0.

A hung job doesn't dump a core, so take one from the live process with
`rocgdb -p <PID> -batch -ex "gcore core.dump"`. Inside a container, attaching
needs `--cap-add=SYS_PTRACE` on hosts with Yama `ptrace_scope=1`, the Ubuntu
default; without it, `rocgdb` fails with `ptrace: Operation not permitted`. For
the GPU side of a hang, see [Hang investigation](#2-hang-investigation).

To also get the crashing stacks in the job log, which helps when no core is
kept, set `PYTHONFAULTHANDLER=1`, which prints the Python traceback on a crash
for both JAX and TF. For JAX, also install its native failure-signal
handler at the start of the program. The handler is a private API that JAX's
own tests use:

```python
from jax._src import util

util.install_failure_signal_handler()
```

On a crash it prints the native stack, with function names for the JAX/XLA
libraries, before the Python traceback. The process still dies from the signal,
so the core dump is still written.

Cores contain process memory, such as inputs, weights, and credentials, so
restrict who can read them.

### 1.4. Analyze a core with the debug files

Open the core in a container from the same image, so the binaries sit at the
same paths as in production, and copy the build-ID store into `/usr/lib/debug`,
which `rocgdb` searches by default:

```bash
mkdir -p /usr/lib/debug && cp -r symbols/.build-id /usr/lib/debug/
rocgdb python3 core.dump
```

Use the `python3` that crashed; for XSE, pass the server binary instead.
TheRock pip-based JAX images have `rocgdb` on
`PATH`, the TF images have it at `/opt/rocm/bin/rocgdb`, and in the
rocmless build image it's `${ROCM_DIST}/bin/rocgdb`.

In `rocgdb`, `thread apply all bt` prints every thread's stack with files and
lines, and `frame <N>` followed by `info locals` shows a frame's variables.
Without the debug files you still get function names, but no files, lines, or
arguments.

To show source lines too, point `rocgdb` at checkouts of the same commits.
Bazel records paths relative to its execution root, so XLA files appear as
`external/xla+/xla/...` and the project's own files as `jaxlib/...`,
`tensorflow/...`, or XSE's `runtime/...` and `data/...`; `info source` shows
what a frame recorded. For JAX:

```gdb
set substitute-path external/xla+ /path/to/xla
directory /path/to/jax
```

For TensorFlow, XLA lives inside the TF checkout:

```gdb
set substitute-path external/xla+ /path/to/tensorflow/third_party/xla
directory /path/to/tensorflow
```

For XSE, check out the XLA commit that the `archive_override` in XSE's
`MODULE.bazel` pins:

```gdb
set substitute-path external/xla+ /path/to/xla
directory /path/to/xla-serving
```

To serve the debug files from one place instead of copying them, run a
[debuginfod](https://sourceware.org/elfutils/Debuginfod.html) server over
`symbols/`, set `DEBUGINFOD_URLS` to its address, and run
`set debuginfod enabled on` in `rocgdb`, where it's off by default.

Even with the debug files, optimized code shows some variables as
`<optimized out>`, and some calls are inlined away. The core also has no GPU
state, such as wavefronts and queues, and XLA generates most of its GPU kernels
when it compiles a program, so the binaries' debug info doesn't cover them.
Use the [hang investigation](#2-hang-investigation) tools for the GPU side.

## 2. Hang investigation

Helpers that drive `gdb`, `rocgdb`, `umr`, the ROCR Debug Agent
(`librocm-debug-agent`), and Remote Debug Lib (RDL) to inspect a hung
process and its GPU state. Typical use cases:

- Attaching `gdb` / `rocgdb` to a stuck XLA worker and capturing host- and
  device-side backtraces across all ranks.
- Inspecting in-flight HIP streams, kernels, and queues via `rocgdb`.
- Dumping GPU register state, wavefront status, ring-buffer contents, and
  shader-engine activity with [`umr`](https://gitlab.freedesktop.org/tomstdenis/umr)
  (AMD's User Mode Register debugger) to determine whether a kernel is
  genuinely stuck, waiting on a fence, or blocked on an RDMA / SDMA
  completion.
- Loading the [ROCR Debug Agent](https://rocm.docs.amd.com/projects/rocr_debug_agent/en/latest/)
  (`HSA_TOOLS_LIB=librocm-debug-agent.so.2`) into the ROCr runtime to dump
  the state of every AMD GPU wavefront on a queue error (memory violation,
  `s_trap 2`, illegal instruction) or on demand via
  `kill -s SIGQUIT <pid>` (equivalently `Ctrl-\`). This is the lightest-
  weight way to get a per-wavefront snapshot of a hung XLA / MORI job
  without re-running under a debugger.
- Using Remote Debug Lib (RDL) for multi-tenancy VM environments where
  direct `umr` / kernel-level access is not available. RDL exposes a
  remote-attach surface so the host or a privileged sidecar can collect
  the same hang-triage signals (GPU queues, kernel state, fences) from
  inside a guest VM that lacks the host privileges `umr` would normally
  require.

## 3. NaN / numerical-correctness investigation

Tools for catching and localising NaN (and other anomalous numerical outputs)
produced by HLO computations and collective ops. They cover:

- Scanning intermediate buffers for NaN / Inf and reporting the first offending
  HLO instruction, buffer index, and rank.
- Comparing per-rank outputs across collective boundaries to isolate whether a
  NaN originates from compute or from communication.
- Lightweight wrappers for re-running a captured execution under stricter
  numerical checks.
