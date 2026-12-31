# Source — `detr`

A compact Flax **DETR** — end-to-end object detection with a transformer.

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

- `img f32[4,224,224,3]`, `tgt_cls s32[4,100]`, `tgt_box f32[4,100,4]` — batch
  4 at 224x224, 100 object queries.
- 256 hidden, 8 heads, 2048 FFN.
- `optax.adamw`.

## `training/`

Forward, set-prediction loss, `jax.grad`, adamw update. **The Hungarian matching
runs host-side**, so it is not part of the HLO: the module takes the already
matched targets as inputs.

Multi-GPU is **FSDP**: each parameter's first N-divisible axis is sharded over
the `fsdp` mesh axis.

## `inference/`

The forward pass of the same network at the same shapes, sharded the same way.

See [`../../README.md`](../../README.md) for the corpus-wide provenance note.
