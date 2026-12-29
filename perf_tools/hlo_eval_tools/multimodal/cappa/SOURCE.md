# Source — `cappa`

**CapPa** — an image-captioning model: a ViT encoder with an autoregressive text
decoder — from Google Research's `big_vision`.

| | |
| --- | --- |
| Upstream | [google-research/big_vision](https://github.com/google-research/big_vision), `big_vision.models.proj.cappa.cappa` |
| Lowered with | `jax`/`jaxlib` 0.10.2, `flax` 0.12.7, `optax` 0.2.8, `einops`, `ml_collections`, `absl-py` |
| Modules | `training/{1,2,4,8}gpu`, `inference/{1,2,4,8}gpu` |

Weights are randomly initialised and the batch is synthetic: the corpus is
compilation-only, so no checkpoint or dataset is involved. `big_vision` is not
on PyPI — clone it and put the checkout on `PYTHONPATH`.

## Model configuration

```python
cappa.Model(num_heads=8, mlp_dim=2048, emb_dim=512, vocab_size=32000,
            seq_len=64)
```

Widths 512/2048 and vocab 32000 are cappa's own defaults.

## Shapes

`img f32[8,224,224,3]`, `text s32[8,64]` — batch 8 at 224x224, 64 text tokens.

## `training/`

Forward, captioning loss, `jax.grad`, `optax.adamw(1e-4)` update, as one step.
Multi-GPU is **FSDP**: each parameter's first N-divisible axis is sharded over
the `fsdp` mesh axis.

## `inference/`

The forward pass of the same model at the same config and shapes, sharded the
same way.

See [`../../README.md`](../../README.md) for the corpus-wide provenance note.
