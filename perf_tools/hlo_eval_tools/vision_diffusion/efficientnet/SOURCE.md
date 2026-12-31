# Source — `efficientnet`

A compact Flax **EfficientNet-B0**.

> **No upstream reference.** This model has no canonical JAX/Flax implementation
> in the source stack. It was dumped from a compact Flax implementation that
> lived only in the original dumping container and was never checked in. What
> the committed modules pin down is recorded below; an implementation
> reconstructed from those shapes was verified against them by opcode histogram.

| | |
| --- | --- |
| Upstream | none — see above |
| Lowered with | `jax`/`jaxlib` 0.10.2, `flax` 0.12.7, `optax` 0.2.8 |
| Modules | `training/{1,2,4,8}gpu`, `inference/{1,2,4,8}gpu` |

Weights are randomly initialised and the batch is synthetic: the corpus is
compilation-only, so no checkpoint or dataset is involved.

## What the committed modules pin down

- `img f32[32,224,224,3]`, `labels s32[32]` — batch 32 at 224x224.
- BatchNorm state in the train state.
- Channel widths 1152/672/480/240/192/144 — that is EfficientNet-B0.
- `optax.adamw`.

## `training/`

Batch 32 at every device count. Forward, cross-entropy, `jax.grad`, adamw
update, with the BatchNorm statistics carried through the step. Multi-GPU is
**FSDP**: each parameter's first N-divisible axis is sharded over the `fsdp`
mesh axis.

## `inference/`

The forward pass of the same network, sharded the same way.

**The batch is not the same across leaves**: `1gpu` is `img f32[32,224,224,3]`
like training, but `2/4/8gpu` are `f32[8,224,224,3]` — batch 8. The 1-GPU
inference timing is therefore not comparable with its own multi-GPU siblings.
The same split applies to [`../vit`](../vit/SOURCE.md),
[`../mlp_mixer`](../mlp_mixer/SOURCE.md) and
[`../resnet50`](../resnet50/SOURCE.md).

See [`../../README.md`](../../README.md) for the corpus-wide provenance note.
