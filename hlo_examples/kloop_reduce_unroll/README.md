# HLO examples: kLoop reduction unroll on gfx1151

**Not for merge.** This is analysis material for the fix in the previous commit ("Don't unroll kLoop reductions over the minor-most dimension"). Drop this commit before upstreaming.

All files come from XLA dumps (`--xla_dump_to`, `--xla_dump_hlo_as_text`) on a Radeon 8060S (gfx1151):
- JAX 0.12.1 with the ROCm PJRT plugin built from XLA 97b8433b3e (the commit JAX 0.12.1 pins), with and without the fix.
- `metadata={...}` and the source-location tables were removed. Nothing else was changed.

## Single-fusion modules

Each file holds one kLoop fusion: its fused computation, its reducers, and an `ENTRY` that passes parameters into the fusion. The fused computations have the same form as XLA's emitter tests (e.g. `xla/codegen/emitters/tests/loop/vectorize_reduce.hlo`, which runs through `gpu_fusion_to_mlir` and `emitters_opt`). They have not been run through those tools here.

"Unpatched" is the 0.12.1 pin as released. "Fixed" adds this PR's change. Threads = blocks x 128. Times are GPU kernel time per launch from the profiler, median of 3 runs unless noted.

| File | Reduce | Threads, unpatched -> fixed | GPU us, unpatched -> fixed |
|---|---|---|---|
| `mjx_so101_line_search_minor_reduce_3out.hlo` | 3 outputs, `f32[4096,3,12]{2,1,0}` over dim 2 (minor) | 3072 (unroll 4) -> 12288 (1) | 41.8 -> 12.9 (one profile each, 1540 launches) |
| `minor_reduce_heavy_3out_f32_4096x3x12.hlo` | same shape, synthetic, tanh/exp/sin prologue | 3072 -> 12288 | 20.17 -> 9.09 |
| `minor_reduce_heavy_f32_16384x12.hlo` | `f32[16384,12]` over dim 1 (minor), same prologue | 4096 -> 16384 | 6.88 -> 3.76 |
| `minor_reduce_f32_16384x12.hlo` | `f32[16384,12]` over dim 1 (minor) | 4096 -> 16384 | 1.28 -> 1.21 |
| `major_reduce_f32_8x16384.hlo` | `f32[8,16384]` over dim 0 (major) | 4096 -> 4096 (unroll 4 kept) | 1.09 -> 1.08 (unroll 1: 1.24) |
| `major_reduce_heavy_f32_8x16384.hlo` | `f32[8,16384]` over dim 0, tanh/exp/sin prologue | 4096 -> 4096 (unroll 4 kept) | 5.21 -> 5.21 (unroll 1: ~3.1, single run) |

What the files show:
- With the reduced dimension minor-most, the reduce input loads stay scalar after unrolling. In the MJX fusion's code object it is 195 `global_load_b32` per thread either way, and VGPRs go 126 -> 212.
- With the reduced dimension major, unroll 4 turns 9 `global_load_b32` into 9 `global_load_b128` (`major_reduce_f32_8x16384`), which is why that case keeps the unroll.
- The last row is not addressed by the fix: with an expensive prologue, unroll 4 on a major-dim reduction is still slower on gfx1151.

How the synthetic fusions were made: a chain of 64 dependent steps in one `jax.jit`. Each step is one reduction, e.g. `y = jnp.sum(x * y[None, :], axis=0) / 8` (major) or `jnp.sum(x * y[:, None], axis=1) / 12` (minor). The heavy variants replace `x * y` with `tanh(x * y) * exp(-x) + sin(x + y)`, and the 3-output variant computes three such reductions of `x`, `x + 1` and `x * x`. To keep them on the native kLoop emitter, the dumps used `--xla_gpu_experimental_enable_fusion_autotuner=false --xla_disable_hlo_passes=triton-softmax-rewriter`. Otherwise they become Triton fusions.

## Whole MJX step

- `mjx_so101_step.before_optimizations.hlo`: one jitted call of MuJoCo MJX 3.14 on the SO-101 arm from MuJoCo Menagerie. Contacts are disabled, with 4096 environments under `vmap` and 20 steps under `lax.scan`. This is the module JAX passes to XLA.
- `mjx_so101_step.after_optimizations.hlo`: the same module after XLA:GPU optimizations, on the unpatched build. The slow fusion is `%loop_reduce_fusion.1`, which calls `%fused_reduce.2`, inside the solver's line-search loop.

With the fix, the optimized module has the same fusions. Only the launch dimensions of the minor-dim reduction fusions change. A few autotuner choices also differ between runs (Triton vs native for three transpose fusions, and GEMM algorithm configs); they are unrelated to this change.

SO-101 throughput (env-steps/s, 4096 envs, MJX 3.14, median of 3) is 540k unpatched and 796k fixed.
