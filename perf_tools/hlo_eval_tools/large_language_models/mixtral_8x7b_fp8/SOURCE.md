# Source — `mixtral_8x7b_fp8`

MaxText **Mixtral 8x7B** with `quantization=fp8` (Flax's delayed scaling).
Training only — the same model without quantization is
[`../mixtral_8x7b`](../mixtral_8x7b/SOURCE.md), and only the quantization
differs.

| | |
| --- | --- |
| Upstream | [AI-Hypercomputer/maxtext](https://github.com/AI-Hypercomputer/maxtext) at [`87331f618a`](https://github.com/AI-Hypercomputer/maxtext/commit/87331f618a942660356a4958a64b27a88fdf0e80) (2026-06-26; the Linen model is its default) |
| Model config | `model_name=mixtral-8x7b quantization=fp8 sparse_matmul=false` |
| Lowered with | `jax`/`jaxlib` 0.10.2 (released wheels), `flax` 0.12.7, `optax` 0.2.8, `absl-py` 2.5.0 — MaxText's `base_requirements` resolved as of 2026-07-09 |
| Container | `ghcr.io/rocm/jax-ubu22.rocm7.2.4`, system Python 3.12, MaxText checked out at `/tf/jax-lab/targets/maxtext_release/maxtext` |
| Modules | `training/{1,2,4,8}gpu` |

A module records the paths and line numbers of the Python sources it was traced
from, so reproducing one byte for byte takes the same packages at the same
paths — hence the container and checkout path above.

## `training/`

The `8gpu` leaf was dumped on 8 visible GPUs with FSDP, global batch 96 x 2048
tokens — the configuration of the BF16 module beside it. `sparse_matmul=false`
is required, as for the BF16 model: the default MoE path is a Pallas megablox
kernel, and the checked-in modules carry no Pallas custom call and no
`ragged-dot`.

```sh
cd /tf/jax-lab/targets/maxtext_release/maxtext
PYTHONPATH=src JAX_ENABLE_COMPILATION_CACHE=false \
XLA_FLAGS="--xla_dump_to=<dump_dir> --xla_dump_hlo_as_text" \
python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml \
  run_name=dump base_output_directory=<out_dir> hardware=gpu \
  dataset_type=synthetic enable_checkpointing=false jax_cache_dir="" steps=1 \
  attention=dot_product model_name=mixtral-8x7b sparse_matmul=false \
  quantization=fp8
```

Dropping `quantization=fp8` gives the BF16 module instead. The `1/2/4gpu`
leaves follow their BF16 siblings, lowered on the CPU backend with
`--xla_force_host_platform_device_count=N` and `hardware=cpu
skip_jax_distributed_system=true`.

`JAX_ENABLE_COMPILATION_CACHE=false` and `jax_cache_dir=""` keep a cached
executable from skipping the compile, and with it the dump. The run writes two
`jit_train_step.before_optimizations.txt` modules differing in one source
location; the leaf holds the first. Both are written when the step is compiled,
so the dump is complete even if the run fails afterwards.

## What the quantization adds

32 of the module's 57 dots take FP8 operands — 8 quantized matmuls per layer:
the 7 the dense models quantize (query, key, value, attention output, and the
three MLP matmuls) plus the MoE router. Each keeps a scale and a 1024-step amax
history per input, kernel and output gradient, all of which are train state, so
the module takes 48 more arguments than the BF16 one.

There is no inference leaf: `decode.py` asserts against `quantization=fp8`
outright. See [FP8 training modules](../../README.md#fp8-training-modules) for
the full write-up, including what the FP8 dots should compile to on gfx950.
