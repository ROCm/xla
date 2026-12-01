# ROCm Collective Capture Check Tool

A single-source HIP + RCCL check for one regression class: **RCCL creating HIP streams while
collectives are captured into a HIP graph**. It captures collectives the way XLA records them into
command buffers, counts every HIP stream created during the captures, replays the graphs, and
checks the results. Run it on each ROCm version to catch the regression without running a model.

## Why this matters

With `COLLECTIVES` in `--xla_gpu_enable_command_buffer`, XLA records collectives into command
buffers by stream capture, one thread or process per GPU, and re-captures them whenever their
buffers move (with the default BFC allocator that can be every step).

RCCL releases based on NCCL 2.26.3 and later join their internal device stream to the capture in
`ncclStreamAdvanceToEvent` (`src/misc/strongstream.cc`) by creating a temporary non-blocking
stream, reading its capture dependencies and destroying it again. That is one
`hipStreamCreateWithFlags` + `hipStreamDestroy` per captured launch. On ROCm, creating a stream
allocates memory through ROCr, which is far more expensive than on CUDA, and concurrent creates
from several GPU threads of one process contend for the same allocator. The same code exists in
NCCL; only the per-call price differs.

RCCL fixed this for single-stream captures in
[ROCm/rocm-systems#14118](https://github.com/ROCm/rocm-systems/pull/14118): when the captured
launch uses one user stream, RCCL copies the launch stream's capture frontier instead of creating a
temporary stream (`ncclStreamAdvanceToStream`). XLA issues each collective on a single stream, so
this is the case the tool checks. Captures that span several user streams still take the old path
by design and are out of scope.

`hipStreamCreate` itself staying expensive is a separate, known property of the HIP runtime. This
tool only checks that RCCL does not call it inside a capture.

## What it checks

For each collective (`allreduce`, `allgather`, `reducescatter`, `alltoall`, `broadcast`,
`sendrecv` ring), on every rank at once:

1. Eager warmup, then `--warmup-captures` unmeasured captures. RCCL connects peers lazily and keeps
   one spare capture stream per strong stream, so streams created during the first collective and
   the first captures are expected and excluded.
2. `--iters` measured captures. Each one: all ranks meet at a barrier, `hipStreamBeginCapture`
   (`thread_local` mode by default, as XLA), `--ops-per-capture` back-to-back collectives,
   `hipStreamEndCapture`, `hipGraphInstantiate`, `hipGraphLaunch`, synchronize, compare the whole
   output buffer with the expected values, destroy the graph.

A collective **PASSes** when no HIP stream was created anywhere in the process during its measured
captures **and** every replay produced the expected values. Timings (capture, instantiate, replay)
and the graph shape (node and edge count, whether every rank built the same graph, whether it is
stable across captures) are reported but never gated on.

### How streams are counted

The binary defines `hipStreamCreate`, `hipStreamCreateWithFlags`, `hipStreamCreateWithPriority` and
`hipStreamDestroy` and exports them (the linker does so because librccl references them;
`-rdynamic` makes it explicit), so librccl's calls bind to these definitions before `libamdhip64`
(the executable comes first in the global lookup, the same rule an `LD_PRELOAD` shim relies on). Each call is counted,
attributed to librccl or not by its return address, and forwarded to the HIP runtime.

The tool checks that this took effect before trusting a zero: a global lookup of the symbols must
find the tool's definitions, and RCCL's communicator setup (which always creates streams) must have
been counted. Otherwise it prints `stream counting : NOT ENGAGED` and exits with code 2.

### Topologies

| Layout | Flag | Covered |
| --- | --- | --- |
| One process, one thread per GPU | `--procs threads` (default) | yes |
| One process per GPU, one host | `--procs fork` | yes |
| Multiple hosts | | no (needs an MPI-style bootstrap); RCCL's capture path is the same code, but not exercised here |

In both covered layouts a supervisor process that never initializes HIP forks the workers, so it
can report a crash or a hang (`--timeout-sec`) with each rank's last collective and iteration.

### RCCL algorithm selection

RCCL may route some collectives through MSCCL on some GPU counts and message sizes (seen with
RCCL 2.27.7 for `allreduce` and `alltoall` on 8 gfx942 GPUs). That path does not go through
`ncclStreamAdvanceToEvent`, so it can pass even on an RCCL that still creates temporary streams on
its ordinary launch path. Run with `RCCL_MSCCL_ENABLE=0` (as `validate.sh` does) to check the
ordinary path for every collective. The graph node count in the report shows when a different
path was taken.

## Building

Single source file, no build system. Keep `-rdynamic` (stream counting depends on the exported
HIP entry points):

```bash
hipcc -O3 -std=c++17 rocm_collective_capture_check_tool.cpp -rdynamic -lrccl -ldl -pthread \
  -o rocm_collective_capture_check_tool
```

Requirements: at least 2 AMD GPUs and a ROCm installation providing `hipcc` and RCCL.

## Usage

```bash
./rocm_collective_capture_check_tool                         # all visible GPUs, all collectives
./rocm_collective_capture_check_tool --procs fork            # one process per GPU
RCCL_MSCCL_ENABLE=0 ./rocm_collective_capture_check_tool     # ordinary RCCL launch path only
./rocm_collective_capture_check_tool --num-gpus 4 --collectives allreduce,allgather \
  --ops-per-capture 4 --csv capture.csv --label 7.2.4
```

Flags accept both `--flag value` and `--flag=value`.

| Flag | Default | Description |
| --- | --- | --- |
| `--num-gpus N` | all visible | Ranks, one per GPU. At least 2. |
| `--procs threads\|fork` | `threads` | One process with a thread per GPU, or one process per GPU. |
| `--collectives LIST` | all | Comma list of `allreduce,allgather,reducescatter,alltoall,broadcast,sendrecv`. |
| `--iters N` | `50` | Measured captures per collective. |
| `--ops-per-capture N` | `1` | Collectives captured back to back into one graph. |
| `--count N` | `1048576` | Floats per rank (per peer for `alltoall`). |
| `--warmup-captures N` | `3` | Unmeasured captures before the measured ones. |
| `--capture-mode MODE` | `thread_local` | `thread_local`, `global` or `relaxed`. |
| `--timeout-sec N` | `600` | Kill the workers and report `HANG` after N seconds. |
| `--csv PATH` | disabled | Append one row per collective (header written once). |
| `--label STR` | compiled HIP version | ROCm release tag stamped into the CSV `rocm_version` column. |
| `-h`, `--help` | | Print help and exit. |

Exit code: `0` every collective passed, `1` a check failed, `2` stream counting not engaged,
`3` a worker crashed or hung, `64` bad flags.

## Reading the output

```text
stream counting : engaged (communicator setup created ... streams, ... from librccl)

== allgather
  streams created during captures : 160 (in capture calls 160, by librccl 160; destroyed 160)   expect 0
  replay results                  : 0 of 160 wrong
  graph per capture               : 1 nodes, 0 edges; same on all ranks: yes; stable across captures: yes
  capture host time (us)          : p50 ...  p90 ...  max ...  (per op p50 ...)
  instantiate / replay p50 (us)   : ... / ...
  verdict                         : FAIL - HIP streams created while capturing
```

- **streams created during captures**: every HIP stream created in the process(es) between the
  first and the last measured capture. `in capture calls` is the part created by the capturing
  thread between `hipStreamBeginCapture` and `hipStreamEndCapture`, `by librccl` the part whose
  caller is librccl. An RCCL with the temporary-stream path shows exactly
  `iters x ops-per-capture x ranks`, all three equal.
- **replay results**: replays whose output buffer differed from the expected values in any element.
- **capture host time**: wall time of `hipStreamBeginCapture` .. `hipStreamEndCapture` on each rank,
  over all ranks and measured captures; `per op` divides by `--ops-per-capture`. This is the time
  XLA spends per re-captured collective.

The banner prints the HIP runtime and RCCL versions that actually loaded, so a run against swapped
libraries is self-describing.

## CSV output

With `--csv PATH`, one row per collective is appended; the header is written only when the file is
empty, so runs on several ROCm versions can share one file.

| Column | Meaning |
| --- | --- |
| `timestamp_iso` | Local time the row was written. |
| `rocm_version`, `label` | `--label` if set, else the compiled HIP version; raw `--label`. |
| `hip_version`, `hip_runtime_version`, `hip_driver_version` | Compile-time HIP, `hipRuntimeGetVersion()`, `hipDriverGetVersion()`. |
| `rccl_version` | `ncclGetVersion()` of the loaded librccl. |
| `gpu_arch` | `gcnArchName` of device 0. |
| `procs`, `num_ranks` | `threads` or `fork`, rank count. |
| `collective`, `ops_per_capture`, `count`, `iters`, `warmup_captures`, `capture_mode` | Run configuration. |
| `streams_created_measured` | Streams created during the measured captures (gated: must be 0). |
| `streams_created_in_capture` | Of those, created by the capturing thread inside the capture calls. |
| `streams_created_by_rccl_measured`, `streams_created_by_rccl_init` | Created by librccl during the measured captures, and during communicator setup (must be > 0). |
| `replays`, `bad_replays` | Replays checked and replays with wrong output (gated: must be 0). |
| `graph_nodes`, `graph_edges`, `graph_same_all_ranks`, `graph_stable` | Shape of the captured graph. |
| `capture_us_p50`, `capture_us_p90`, `capture_us_max`, `capture_us_per_op_p50` | Capture host time, microseconds. |
| `instantiate_us_p50`, `replay_us_p50` | Instantiate and launch-to-synchronize time, microseconds. |
| `verdict` | `PASS`, `FAIL` or `UNVERIFIED` (counting not engaged). |

## Regression workflow: comparing ROCm versions

Either build one binary per ROCm version, or build once and point `LD_LIBRARY_PATH` at another
version's `libamdhip64.so.7` and `librccl.so.1`. `hipcc` records the build's ROCm in `RUNPATH`,
which `LD_LIBRARY_PATH` overrides; check the banner's runtime and RCCL versions to confirm what
loaded.

```bash
./validate.sh ./rocm_collective_capture_check_tool
LD_LIBRARY_PATH=<other ROCm>/lib ./validate.sh ./rocm_collective_capture_check_tool
```

## Regression validation (`validate.sh`)

`validate.sh` runs the same binary in four arms and prints one row per arm with its exit code,
the total streams created during captures and the per-collective verdicts:

| Arm | Why |
| --- | --- |
| one process, a thread per GPU | XLA's single-process layout; concurrent creates contend inside one process |
| one process per GPU | XLA's multi-process layout |
| `RCCL_MSCCL_ENABLE=0` | forces RCCL's ordinary launch path for every collective |
| two collectives per capture | several collectives in one graph, as in an XLA command buffer |

```bash
bash validate.sh ./rocm_collective_capture_check_tool
ITERS=50 NUM_GPUS=4 bash validate.sh ./rocm_collective_capture_check_tool
```

Expected: on an RCCL that still creates a temporary stream per captured launch, every arm fails
with `streams_created` equal to iterations x collectives per capture x ranks for each collective
on the ordinary path. On an RCCL with the fix, every arm passes with `streams_created=0`. Capture
host time drops substantially with the fix, most of all in the one-process layout.
