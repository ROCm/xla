# Source — `imagenette`

A compact Flax **ResNet-18 with a 10-class head** — Imagenette is the 10-class
subset of ImageNet the head is sized for.

> **No upstream reference.** This model has no canonical JAX/Flax implementation
> in the source stack. It was dumped from a compact Flax implementation that
> lived only in the original dumping container
> (`/root/hlo_dump/resnet_model.py`) and was never checked in. What the
> committed modules pin down is recorded below; an implementation reconstructed
> from those shapes was verified against them by opcode histogram.

| | |
| --- | --- |
| Upstream | none — see above |
| Lowered with | `jax`/`jaxlib` 0.10.2, `flax` 0.12.7, `optax` 0.2.8 |
| Modules | `training/{1,2,4,8}gpu`, `inference/{1,2,4,8}gpu` |

Weights are randomly initialised and the batch is synthetic: the corpus is
compilation-only, so no checkpoint or dataset is involved.

## What the committed modules pin down

- `images f32[32,224,224,3]`, `labels s32[32]` — batch 32 at 224x224.
- BatchNorm state in the train state.
- 16 3x3 convolutions and 3 1x1 downsample convolutions, head bias `[10]` —
  that is ResNet-18 with 10 classes.
- **Momentum SGD**, not adamw: the module traces
  `optax/transforms/_accumulation.py` and carries one optimizer state per
  parameter rather than adam's mu + nu.

## `training/`

Forward, cross-entropy, `jax.grad`, momentum-SGD update, with the BatchNorm
statistics carried through the step. Multi-GPU is **FSDP**: each parameter's
first N-divisible axis is sharded over the `fsdp` mesh axis.

## `inference/`

The forward pass of the same network at the same shapes, sharded the same way.

Not to be confused with [`../resnet50`](../resnet50/SOURCE.md), which is a real
big_vision BiT ResNetV2-50 at 1000 classes.

See [`../../README.md`](../../README.md) for the corpus-wide provenance note.
