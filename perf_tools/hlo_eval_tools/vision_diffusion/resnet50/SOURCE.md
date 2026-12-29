# Source — `resnet50`

**BiT ResNetV2-50** from Google Research's `big_vision` — the corpus's
convolutional reference point.

| | |
| --- | --- |
| Upstream | [google-research/big_vision](https://github.com/google-research/big_vision), `big_vision.models.bit_paper` |
| Model | `bit_paper.Model(num_classes=1000, depth=50, width=1)` |
| Lowered with | `jax`/`jaxlib` 0.10.2, `flax` 0.12.7, `optax` 0.2.8, `einops`, `ml_collections`, `absl-py` |
| Modules | `training/{1,2,4,8}gpu`, `inference/{1,2,4,8}gpu` |

Weights are randomly initialised and the batch is synthetic: the corpus is
compilation-only, so no checkpoint or dataset is involved. `big_vision` is not
on PyPI — clone it and put the checkout on `PYTHONPATH`.

## `training/`

`img f32[32,224,224,3]`, `labels s32[32]` — batch 32 at 224x224, 1000 classes,
at every device count. Final width 2048 at depth 50 is what pins this to
ResNetV2-50.

Forward, loss, `jax.grad`, update — **momentum SGD** (`optax.sgd(0.1,
momentum=0.9)`), not adamw like the rest of the big_vision set. The committed
module traces `optax/transforms/_accumulation.py` and carries exactly one
optimizer state per parameter rather than adam's mu + nu, which is how the
optimizer was identified.

Multi-GPU is **FSDP**: each parameter's first N-divisible axis is sharded over
the `fsdp` mesh axis.

## `inference/`

The forward pass of the same model at the same config, sharded the same way.

**The batch is not the same across leaves**: `1gpu` is `img f32[32,224,224,3]`
like training, but `2/4/8gpu` are `f32[8,224,224,3]` — batch 8. The 1-GPU
inference timing is therefore not comparable with its own multi-GPU siblings.
The same split applies to [`../vit`](../vit/SOURCE.md),
[`../mlp_mixer`](../mlp_mixer/SOURCE.md) and
[`../efficientnet`](../efficientnet/SOURCE.md).

Not to be confused with [`../imagenette`](../imagenette/SOURCE.md), which is a
10-class ResNet-18 with no upstream reference.

See [`../../README.md`](../../README.md) for the corpus-wide provenance note.
