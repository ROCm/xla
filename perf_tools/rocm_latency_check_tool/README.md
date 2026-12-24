# ROCm Latency Check Tool

A single-source, HIP-runtime-only micro-benchmark for measuring the **end-to-end
per-request latency** of a DL/LLM-style dispatch pipeline and for **comparing
that latency across different ROCm versions**. It uses only the HIP runtime.

Each request runs the pipeline:

```
H2D  ->  timedBusyKernel  ->  D2D  ->  timedBusyKernel  ->  D2H
```

and the full round-trip is timed. Many consumer threads borrow/return GPU slots
to emulate a TF/JAX/XLA session pool. The tool reports a latency percentile
histogram (min / mean / p50 / p75 / p95 / p98 / p99 / p99.9) plus throughput
(QPS), and can append every report to a CSV that is stamped with the ROCm/HIP
version and the full run configuration.

## Why this pipeline

The compute op is a **fixed-duration on-GPU busy kernel** (`timedBusyKernel`,
which spins on `wall_clock64` for ~80us), not a library GEMM. Using a
deterministic compute duration is deliberate: it removes kernel/algorithm
selection as a variable, so run-to-run and **ROCm-version-to-version**
differences are attributable to **HIP runtime + memory-copy overhead** — which
is exactly what this regression tool is meant to track.

The two busy-kernel stages mimic a real DL/LLM step:

1. **H2D** — load the input tensor onto the device.
2. **timedBusyKernel** — stand-in for the input compute/transpose that produces
   the tensor which is then moved.
3. **D2D** — a device-to-device copy (buffer copy / layout / KV-cache on a single
   GPU, or a cross-GPU transfer with `--d2d-peer`).
4. **timedBusyKernel** — stand-in for the follow-on compute that consumes the
   moved tensor.
5. **D2H** — read the result back to the host.

Because there are **two** busy kernels per request, the synthetic compute portion
of each request is ~2x a single stage (~160us total at the default duration).

The copies use XLA main's typed HIP driver-style async APIs so the tool
exercises the same runtime paths XLA does:

- `hipMemcpyHtoDAsync` for H2D
- `hipMemcpyDtoDAsync` for D2D
- `hipMemcpyDtoHAsync` for D2H

## How it works

- `num-gpus x streams-per-gpu` slots are created; each slot owns one HIP stream
  on which its H2D, compute, D2D, and D2H are serialized (matching TF's aliased
  StreamGroup behavior).
- Producer threads enqueue requests; consumer threads dequeue, borrow a free
  slot, run the pipeline, synchronize, record the wall-clock latency, and return
  the slot.
- Reports are **cumulative** (computed over all requests since start) and are
  printed every `--report-interval-sec`; a final report is printed at the end.
- The run stops after `--duration-sec`; it is not infinite.

## Building

Single source file — compile it with `hipcc` (no math libraries to link;
`-pthread` is needed for `std::thread`):

```bash
hipcc -O3 -std=c++17 rocm_latency_check_tool.cpp -pthread -o rocm_latency_check_tool
```

Requirements:

- An AMD GPU (or several) and a ROCm installation providing `hipcc`. No hipBLASLt.

Without a local ROCm or a local GPU, build and run it on the ROCm RBE pools
instead — see below.

## Running on RBE with Bazel

[`BUILD.bazel`](BUILD.bazel) packages the tool as a HIP binary plus three test
targets. It builds against the **hermetic** ROCm of an XLA checkout and runs on
the ROCm RBE GPU pools, so neither a local ROCm install nor a local GPU is
needed, and the ROCm version under test is a flag rather than a system
installation.

| Target | Pool | Runs |
| --- | --- | --- |
| `latency_check_1gpu` | single-GPU | `--num-gpus 1 --duration-sec 30` |
| `latency_check_2gpu` | multi-GPU | `--num-gpus 2 --d2d-peer --duration-sec 30` |
| `latency_check_4gpu` | multi-GPU | `--num-gpus 4 --d2d-peer --duration-sec 30` |
| `latency_check_8gpu` | multi-GPU | `--num-gpus 8 --d2d-peer --duration-sec 30` |
| `validate` | single-GPU | [`validate.sh`](validate.sh)'s dynamic hardware-queue A/B |

`rbe_test.sh` appends `$LATENCY_FLAGS` after a target's own arguments, and the
tool's parser takes the last occurrence of a flag, so a run can override any of
them — including turning `--d2d-peer` back off with `--no-d2d-peer`. The perf
nightly does exactly that (`--duration-sec 180 --no-d2d-peer`): its
`latency.csv` is a continuous published series, and `perf-metrics/trends.py`
keys rows by `(mode, num_gpus)` alone, so a peer-copy run would merge into the
intra-device history and read as a step regression that is really a config
change.

This repo is not a Bazel workspace, so the package is built from an XLA
checkout, which adds `perf_tools/` to its build as the repository
`@perf_tools` (`--inject_repository`), and run through
[`dev_tools/run_test.sh`](../../dev_tools/README.md), which supplies the ROCm
configs, the hermetic toolchain and CI's remote-cache keys. XLA stays the root
module, so its `MODULE.bazel` and bazelrc configs apply unchanged, and nothing
is written into the XLA checkout. From the root of this repo:

```bash
# <dir|ref>: an XLA checkout, or a git ref to check out into worktrees/<ref>.
dev_tools/run_test.sh --xla origin/main --config=rocm_rbe_internal \
  --inject_repository=perf_tools="$PWD/perf_tools" \
  @perf_tools//rocm_latency_check_tool:latency_check_1gpu \
  --test_output=all --nocache_test_results \
  --remote_download_regex='.*/testlogs/external/[^/]*perf_tools/.*'
```

Edits to the sources and `BUILD.bazel` here are picked up directly.

Two flags above are not optional for benchmarking:

- `--nocache_test_results` — the RBE config caches passing test results, so
  without it a second run replays the first run's numbers.
- `--remote_download_regex=...` — `run_test.sh` builds with
  `--remote_download_minimal`, so the test log and the CSV are only fetched
  back for paths matching it.

The console report is in the test log; the CSV lands in
`bazel-testlogs/external/<canonical name of @perf_tools>/rocm_latency_check_tool/<target>/test.outputs/<target>.csv`. The log
starts with the worker's hostname and GPU partitioning (compute/memory
partition, CUs, XCCs, VRAM), so every result says which machine produced it.

`latency_check_2gpu`, `latency_check_4gpu` and `latency_check_8gpu` go to the
multi-GPU pool named by
`TF_ROCM_RBE_MULTI_GPU_POOL`. On Buildbarn those pools are
`linux_x64_multigpu_4` and `linux_x64_multigpu_8`, but `run_test.sh` sets
`linux_x64_multi4`, so a Buildbarn run needs an explicit
`--repo_env=TF_ROCM_RBE_MULTI_GPU_POOL=linux_x64_multigpu_4` (or `_8`) — without
it the test fails to schedule with
`No workers exist for ... Pool linux_x64_multi4`. Keep the override on every run
of a series: it reruns the ROCm repository rule. `latency_check_8gpu` needs the
eight-GPU pool specifically: the tool exits non-zero when `hipGetDeviceCount`
reports fewer devices than `--num-gpus`.

### Note: the tool exits with `_Exit`, skipping HIP runtime teardown

With the hermetic ROCm that `openxla/xla` main currently pins (HIP
`7.17.26434`), the process segfaulted **after** printing its last line
(`Task0 byte-checksum=`), reproducibly, on every RBE worker tried — so a
complete, correct run still reported `FAILED`. Under
`--test_env=AMD_LOG_LEVEL=3` every HIP call the tool makes returns
`hipSuccess` (`hipFree`, `hipStreamDestroy`, `hipHostFree`) and no further HIP
call is logged before the crash: it happens in the runtime's own process
teardown, not in anything the tool does.

`main` therefore calls `std::_Exit` once the benchmark has returned and
released all its GPU resources, which skips that teardown. If a future ROCm
makes the tool crash *before* its final line, that is a real failure and the
test will still report it.

### Tuning a run without touching the BUILD

Tool flags are appended per run, and HIP runtime variables are passed straight
through — the same split `validate.sh` uses:

```bash
dev_tools/run_test.sh --xla origin/main --config=rocm_rbe_internal \
  --inject_repository=perf_tools="$PWD/perf_tools" \
  @perf_tools//rocm_latency_check_tool:latency_check_1gpu \
  --test_output=all --nocache_test_results \
  --remote_download_regex='.*/testlogs/external/[^/]*perf_tools/.*' \
  --test_env=LATENCY_FLAGS="--streams-per-gpu 64 --consumer-threads 64 --busy-kernel-ns 0 --skip-h2d --skip-d2d --skip-d2h" \
  --test_env=DEBUG_HIP_DYNAMIC_QUEUES=0
```

`LATENCY_FLAGS` is appended after the target's own flags, so it overrides them.
A run longer than the test timeout also needs `--test_timeout=<seconds>`.

### Comparing ROCm versions on RBE

The hermetic ROCm tarball is a repo env, so a cross-version comparison is two
runs of the *same* target rather than one binary per ROCm installation. Stamp
each run with a matching label so the CSV rows can be told apart:

```bash
for v in 7.2.2 7.15; do
  dev_tools/run_test.sh --xla origin/main --config=rocm_rbe_internal \
    --inject_repository=perf_tools="$PWD/perf_tools" \
    @perf_tools//rocm_latency_check_tool:latency_check_1gpu \
    --test_output=all --nocache_test_results \
    --remote_download_regex='.*/testlogs/external/[^/]*perf_tools/.*' \
    --repo_env=ROCM_DISTRO_URL="<tarball URL for $v>" \
    --test_env=LATENCY_LABEL="$v"
done
```

Keep the `--repo_env=ROCM_DISTRO_URL=` override on *every* run of a series: it
reruns the ROCm repository rule, so dropping it on the next run re-extracts the
default tarball.

## Usage

Run with defaults:

```bash
./rocm_latency_check_tool
```

List all flags:

```bash
./rocm_latency_check_tool --help
```

Single-GPU run (D2D is an intra-device copy, so this works on one GPU):

```bash
./rocm_latency_check_tool --num-gpus 1 --duration-sec 30 --csv results.csv --label 7.2.1
```

Cross-GPU D2D run (requires at least 2 GPUs):

```bash
./rocm_latency_check_tool --num-gpus 2 --d2d-peer --duration-sec 30 --csv results.csv --label 7.2.1
```

Diagnostic run that skips one copy stage without rebuilding:

```bash
./rocm_latency_check_tool --num-gpus 1 --skip-d2d --duration-sec 30 --csv results.csv --label skip-d2d
```

Flags accept both `--flag value` and `--flag=value`.

## Flags

| Flag | Default | Description |
| --- | --- | --- |
| `--num-gpus N` | `4` | Number of GPUs to use. Must be `<=` the number of visible devices. |
| `--streams-per-gpu N` | `4` | Per-GPU slots/streams. Total slots = `num-gpus * streams-per-gpu`. |
| `--duration-sec N` | `180` | Total measured run length, in seconds. |
| `--report-interval-sec N` | `3` | How often a (cumulative) report is printed / written to CSV. |
| `--target-qps N` | `0` | Paced target QPS. `0` = max throughput (no pacing). |
| `--consumer-threads N` | `16` | Number of consumer threads competing for slots. |
| `--max-queue-size N` | `10000` | Per-consumer bounded request queue size. |
| `--reduced-d2h` | on | Copy back only `--reduced-d2h-bytes` (eval-style small output). |
| `--no-reduced-d2h` | | Copy back the full output matrix instead. |
| `--reduced-d2h-bytes N` | `11800` | Bytes copied back when reduced-D2H is enabled. |
| `--d2d-bytes N` | `0` | Bytes for the D2D copy. `0` = mirror the input (B) size. |
| `--d2d-peer` | off | Make D2D a cross-GPU copy to the neighbor device. Requires `--num-gpus >= 2`. |
| `--no-d2d-peer` | | Keep D2D on the same GPU. Lets a caller undo a target's `--d2d-peer` via `LATENCY_FLAGS`. |
| `--preload-weights` | off | Copy weights A to GPU once at startup instead of H2D'ing them every request. |
| `--no-preload-weights` | | H2D weights A every request. |
| `--extra-h2d-bytes N` | `0` | Bytes for each extra H2D copy. `0` disables extra H2D traffic. |
| `--extra-h2d-count N` | `1` | Number of extra H2D copies per request when `--extra-h2d-bytes` is nonzero. |
| `--skip-h2d` | off | Skip H2D copies for copy-stage isolation. |
| `--skip-d2d` | off | Skip the D2D copy for copy-stage isolation. |
| `--skip-d2h` | off | Skip the D2H copy for copy-stage isolation. |
| `--warmup-iters N` | `20` | Warmup iterations per slot before the measured phase. |
| `--busy-kernel-ns N` | `80000` | Per-busy-kernel GPU duration (ns). `0` = near-nop launch, which puts the tool in a dispatch-bound regime that exposes HIP-runtime / dispatch overhead (used by the [regression validation](#regression-validation-validatesh) case). |
| `--csv PATH` | disabled | Append one row per report to this CSV file (see below). |
| `--label STR` | auto | ROCm release tag stamped into the CSV `rocm_version` column (e.g. `7.2.1`). If omitted, the compiled HIP version is used. |
| `-h`, `--help` | | Print help and exit. |

### D2D: single-GPU vs cross-GPU

By default the D2D stage is an **intra-device** buffer-to-buffer copy, so the
whole tool runs on a single GPU. With `--d2d-peer`, the D2D destination is a
buffer on the **neighbor GPU** `(g+1) % num_gpus`; the tool enables peer access
at startup and the copy becomes a cross-GPU transfer. `--d2d-peer` therefore
requires `--num-gpus >= 2`.

## The compute kernel shape is fixed by design

The busy kernel's **shape** is a compile-time constant, so the compute baseline
stays reproducible across ROCm versions:

- 256 threads per block
- blocks = auto (GPU CU count)
- yields with `s_sleep` while spinning
- duration ≈ 80us (`wall_clock64` spin) by default

Only the per-kernel **duration** is tunable, via `--busy-kernel-ns` (default
`80000`). Leave it at the default for normal cross-version latency comparisons.
Set it to `0` (a near-nop launch) to push the tool into a *dispatch-bound*
regime where HIP-runtime and stream→hardware-queue overhead dominate — this is
what makes the dynamic hardware-queue regression measurable (see below).

## Reading the output

Each console report looks like:

```text
Final Benchmark Statistics ==================================
-- Latency Histogram (us)
             count = 12261
               min = 2391
               max = 25777
              mean = 4687.99
            stddev = 798.48
            median = 4344.00
              75% <= 4406.25
              95% <= 4754.45
              98% <= 14536.06
              99% <= 16994.74
            99.9% <= 22018.08
-- Throughput
       wall_time_s = 6.0040
       total_iters = 12261
               QPS = 2042.15
```

The startup banner echoes the resolved configuration (pipeline, D2D/D2H modes,
busy-kernel config) and the detected ROCm/HIP/runtime/driver versions, so every
console log is self-describing and reproducible.

## CSV output

When `--csv PATH` is set, the tool writes one row per periodic report
(`phase=interval`) plus one final row (`phase=final`). If the file already has
content the header is **not** rewritten and rows are appended, so you can point
many runs (across ROCm versions) at the same file and accumulate them.

Every row is fully self-describing — it carries the ROCm/HIP version, the full
run configuration, and the latency/throughput stats — so the CSV can be loaded
directly into pandas/Excel and filtered or pivoted by `rocm_version` / `label`.

Columns:

| Column | Meaning |
| --- | --- |
| `timestamp_iso` | Local wall-clock time the row was written. |
| `rocm_version` | `--label` if set, else the compiled HIP version string. |
| `hip_version` | Compile-time `HIP_VERSION_MAJOR.MINOR.PATCH`. |
| `hip_runtime_version` | Runtime `hipRuntimeGetVersion()`. |
| `hip_driver_version` | Runtime `hipDriverGetVersion()`. |
| `label` | Raw `--label` value (empty if not passed). |
| `phase` | `interval` for periodic snapshots, `final` for the end-of-run row. |
| `elapsed_sec` | Seconds elapsed when the row was written. |
| `duration_sec`, `report_interval_sec` | Run cadence config. |
| `num_gpus`, `streams_per_gpu`, `total_slots` | Slot topology. |
| `consumer_threads`, `target_qps`, `max_queue_size` | Dispatch config. |
| `reduced_d2h`, `reduced_d2h_bytes` | D2H mode (`1`/`0`) and reduced byte count. |
| `d2d_bytes` | Requested D2D size (`0` = mirror input B size). |
| `d2d_peer` | `1` if the D2D is a cross-GPU (peer) copy, else `0`. |
| `preload_weights` | `1` if weights A are copied to GPU once at startup, else `0`. |
| `extra_h2d_bytes`, `extra_h2d_count` | Extra H2D copy size/count used to simulate additional model tensor traffic. |
| `skip_h2d`, `skip_d2d`, `skip_d2h` | Copy-stage isolation switches (`1` = skipped). |
| `warmup_iters` | Warmup iterations per slot before the measured phase. |
| `compute_op` | Always `timedBusyKernel`. |
| `busy_kernel_ns`, `busy_kernel_threads`, `busy_kernel_blocks`, `busy_kernel_use_sleep` | Busy-kernel config (documents the compute baseline). `busy_kernel_ns` reflects `--busy-kernel-ns` (`0` = near-nop dispatch); `threads`/`use_sleep` are fixed and `blocks=0` = auto. |
| `work_m`, `work_n`, `work_k` | Workload shape that determines the copy sizes. |
| `count`, `qps` | Requests measured so far and throughput. |
| `min_us`, `max_us`, `mean_us`, `stddev_us` | Latency summary (microseconds). |
| `p50_us`, `p75_us`, `p95_us`, `p98_us`, `p99_us`, `p999_us` | Latency percentiles (microseconds). |

## Regression workflow: comparing ROCm versions

1. Build one binary per ROCm version (see [Building](#building)).
2. Run each binary with identical flags, writing into the **same** CSV and
   tagging each with a distinct `--label`:

```bash
./rocm_latency_check_tool_7.2.2 --duration-sec 30 --csv latency.csv --label 7.2.2
./rocm_latency_check_tool_7.15  --duration-sec 30 --csv latency.csv --label 7.15
```

3. Compare the `final` rows (or the percentile columns) across `label`s to spot
   latency/throughput regressions between ROCm versions.

On RBE this needs no per-version binary: the ROCm tarball is a build flag, see
[Comparing ROCm versions on RBE](#comparing-rocm-versions-on-rbe).

## Regression validation (`validate.sh`)

`validate.sh` is a small harness that runs the **same** binary under several
environments/configs and prints a compact QPS + tail-latency table, so a
regression shows up as a gap between rows. HIP **runtime** flags (like
`DEBUG_HIP_DYNAMIC_QUEUES`) are set as an env prefix in front of the binary, not
as tool flags — the tool stays a simple, generic benchmark and you choose the
runtime behavior on the command line.

Run it against a built binary:

```bash
bash validate.sh ./rocm_latency_check_tool           # the built binary
DURATION=20 bash validate.sh ./rocm_latency_check_tool
```

On RBE it is the `@perf_tools//rocm_latency_check_tool:validate` target; `--test_env=DURATION=20`
sets the per-run duration there.

It ships with one worked usage case — the HIP dynamic hardware-queue regression
below — and is structured so you can add more comparisons by copying that block.

### Usage case: the HIP dynamic hardware-queue regression

Recent HIP runtimes map HIP streams onto a small per-device pool of **hardware
queues** (`GPU_MAX_HW_QUEUES`, default **4**). With *dynamic queue management*
enabled (`DEBUG_HIP_DYNAMIC_QUEUES`, default **1**), a stream **releases** its
hardware queue as soon as it goes idle and **re-acquires / re-selects** one on
its next submit:

- When the streams in flight per GPU stay **within** the queue pool, this is
  cheap — a stream simply gets its previous queue back.
- When streams **oversubscribe** the pool (streams/GPU > `GPU_MAX_HW_QUEUES`),
  idle/reused streams keep being re-selected onto *different* physical queues.
  This is the "moving around" that serializes dispatch and inflates latency.

Setting `DEBUG_HIP_DYNAMIC_QUEUES=0` restores a **static** stream→queue mapping
and removes the churn, so the `1`-vs-`0` gap is a direct measure of the
regression.

**Why the default pipeline hides it.** Each default request spends ~160us in the
two busy kernels plus H2D/D2D/D2H copy time, so the per-dispatch queue
acquire/release/re-select overhead (µs-scale) is completely buried; the tool
shows essentially identical numbers with dynamic queues on or off. To expose it,
push the tool into a **dispatch-bound, queue-oversubscribed** regime: many
streams on one GPU with a near-nop op and copies skipped, so per-dispatch queue
management dominates. That is exactly what `validate.sh` does — 1 GPU × 64
streams, 64 threads (16× oversubscription of the 4 queues), `--busy-kernel-ns 0`,
copies skipped — for `DEBUG_HIP_DYNAMIC_QUEUES=1` vs `=0`.

To run it by hand and record CSV rows (the `--label` values below use the
convention `<rocm-version>-dq<0|1>`, where `dq1`/`dq0` just mean
`DEBUG_HIP_DYNAMIC_QUEUES=1`/`=0`; the label is free-form text stamped into the
CSV so you can tell the rows apart):

```bash
# dynamic queues ON (runtime default) — the regressed path
DEBUG_HIP_DYNAMIC_QUEUES=1 ./rocm_latency_check_tool \
  --num-gpus 1 --streams-per-gpu 64 --consumer-threads 64 \
  --skip-h2d --skip-d2d --skip-d2h --busy-kernel-ns 0 \
  --duration-sec 10 --csv qstress.csv --label 7.15-dq1

# dynamic queues OFF (static mapping) — the reference
DEBUG_HIP_DYNAMIC_QUEUES=0 ./rocm_latency_check_tool \
  --num-gpus 1 --streams-per-gpu 64 --consumer-threads 64 \
  --skip-h2d --skip-d2d --skip-d2h --busy-kernel-ns 0 \
  --duration-sec 10 --csv qstress.csv --label 7.15-dq0
```

With dynamic queues on you should see a multi-x drop in QPS and a large blow-up
in the p99/p99.9 tail. Measured on 4× MI355X (gfx950), 1 GPU, 64 streams, 64
threads, near-nop dispatch:

| runtime | `DEBUG_HIP_DYNAMIC_QUEUES` | QPS | mean (µs) | p99 (µs) | p99.9 (µs) |
| --- | --- | ---: | ---: | ---: | ---: |
| ROCm 7.2.2 | `1` (default) | 35,600 | 1,794 | 6,401 | 10,636 |
| ROCm 7.2.2 | `0` | 313,800 | 202 | 231 | 241 |
| the-rock 7.15 | `1` (default) | 97,300 | 656 | 3,748 | 5,837 |
| the-rock 7.15 | `0` | 312,000 | 203 | 231 | 239 |

For contrast, the **default** pipeline (16 streams, no oversubscription) shows
essentially no difference between `1` and `0` on either runtime — which is why
the regression is invisible there.

**Notes**

- `GPU_MAX_HW_QUEUES` (HIP runtime env, default 4) is the per-device queue
  budget; any `--streams-per-gpu` above it triggers the churn, and higher ratios
  amplify it.
- Sweep `--busy-kernel-ns` (0 = near-nop) to see how much per-op compute it takes
  to mask the churn.
- On runtime builds that emit queue logs you can confirm the churn directly with
  `AMD_LOG_LEVEL=3 AMD_LOG_MASK=0x10` and counting the `releaseQueue` /
  `Selected queue` / `acquireQueue` lines (they scale ~linearly with requests
  when dynamic queues are on, and stay near-constant when off).
