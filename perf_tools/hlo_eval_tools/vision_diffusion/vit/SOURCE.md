# Source — `vit`

**ViT-B/16** from Google Research's `big_vision` — pure attention + GEMM, the
reference point for the rest of the vision set.

| | |
| --- | --- |
| Upstream | [google-research/big_vision](https://github.com/google-research/big_vision), `big_vision.models.vit` |
| Model | `vit.Model(num_classes=1000, variant="B/16")`, encoder unscanned |
| Lowered with | `jax`/`jaxlib` 0.10.2, `flax` 0.12.7, `optax` 0.2.8, `einops`, `ml_collections`, `absl-py` |
| Modules | `training/{1,2,4,8}gpu`, `inference/{1,2,4,8}gpu` |

Weights are randomly initialised and the batch is synthetic: the corpus is
compilation-only, so no checkpoint or dataset is involved. `big_vision` is not
on PyPI — clone it and put the checkout on `PYTHONPATH`.

## `training/`

`img f32[32,224,224,3]`, `labels s32[32]` — batch 32 at 224x224, 1000 classes,
at every device count. Widths 768/3072 with 12 heads are what pin this to B/16.

Forward, loss, `jax.grad`, `optax.adamw(1e-4)` update, as one step. Multi-GPU is
**FSDP**: each parameter's first N-divisible axis is sharded over the `fsdp`
mesh axis.

## `inference/`

The forward pass of the same model at the same config, sharded the same way.

**The batch is not the same across leaves**: `1gpu` is `img f32[32,224,224,3]`
like training, but `2/4/8gpu` are `f32[8,224,224,3]` — batch 8. The 1-GPU
inference timing is therefore not comparable with its own multi-GPU siblings.
The same split applies to [`../mlp_mixer`](../mlp_mixer/SOURCE.md),
[`../resnet50`](../resnet50/SOURCE.md) and
[`../efficientnet`](../efficientnet/SOURCE.md); `../imagenette` stays at 32
throughout.

See [`../../README.md`](../../README.md) for the corpus-wide provenance note.
