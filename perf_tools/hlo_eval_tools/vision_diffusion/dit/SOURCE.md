# Source — `dit`

A compact Flax **DiT-B/2** — a diffusion transformer over 32x32x4 latents.

> **No upstream reference.** This model has no canonical JAX/Flax implementation
> in the source stack. It was dumped from a compact Flax implementation that
> lived only in the original dumping container (`/root/hlo_dump/dit_model.py`)
> and was never checked in. What the committed modules pin down is recorded
> below; an implementation reconstructed from those shapes was verified against
> them by opcode histogram.

| | |
| --- | --- |
| Upstream | none — see above |
| Lowered with | `jax`/`jaxlib` 0.10.2, `flax` 0.12.7, `optax` 0.2.8 |
| Modules | `training/{1,2,4,8}gpu`, `inference/{1,2,4,8}gpu` |

Weights are randomly initialised and the batch is synthetic: the corpus is
compilation-only, so no checkpoint or dataset is involved.

## What the committed modules pin down

- `x f32[8,4,32,32]`, `t f32[8]`, `y s32[8]`, `noise f32[8,4,32,32]` — batch 8,
  32x32x4 latents, a timestep and a class label per sample.
- Width 768, depth 12, mlp 3072, and 4608 = 6 x 768 adaLN modulation — that is
  DiT-B, patch 2.
- `optax.adamw`.

## `training/`

The denoising objective over the latents — predict the sampled noise,
minimise MSE — then an adamw update. Multi-GPU is **FSDP**: each parameter's
first N-divisible axis is sharded over the `fsdp` mesh axis.

## `inference/`

The forward pass of the same network at the same shapes, sharded the same way.

See [`../../README.md`](../../README.md) for the corpus-wide provenance note.
