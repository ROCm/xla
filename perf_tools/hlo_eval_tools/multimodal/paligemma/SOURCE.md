# Source — `paligemma`

**PaliGemma** — a full vision-language generative model: a ViT image tower
feeding a Gemma-2B language model — from Google Research's `big_vision`.

| | |
| --- | --- |
| Upstream | [google-research/big_vision](https://github.com/google-research/big_vision), `big_vision.models.proj.paligemma.paligemma` |
| Lowered with | `jax`/`jaxlib` 0.10.2, `flax` 0.12.7, `optax` 0.2.8, `einops`, `ml_collections`, `absl-py` |
| Modules | `training/{1,2,4,8}gpu`, `inference/{1,2,4,8}gpu` |

Weights are randomly initialised and the batch is synthetic: the corpus is
compilation-only, so no checkpoint or dataset is involved. `big_vision` is not
on PyPI — clone it and put the checkout on `PYTHONPATH`.

## Model configuration

```python
paligemma.Model(
    img=ConfigDict({"variant": "B/16", "pool_type": "none"}),
    llm=ConfigDict({"variant": "gemma_2b", "scan": True}),
)
```

`pool_type: "none"` so the image tower hands the LLM a token sequence rather
than a pooled vector. The LLM is `gemma_2b`: 18 **scanned** layers, width 2048,
mlp 16384, vocab 256000 — the scan is what keeps the module from unrolling into
18 copies of the layer.

## Shapes

`img f32[2,224,224,3]`, `text s32[2,32]`, `mask_ar s32[2,32]` — batch 2 at
224x224, 32 text tokens.

## `training/`

Forward, loss, `jax.grad`, `optax.adamw(1e-4)` update, as one step. Multi-GPU is
**FSDP**: each parameter's first N-divisible axis is sharded over the `fsdp`
mesh axis.

## `inference/`

The forward pass of the same model at the same config and shapes, sharded the
same way.

See [`../../README.md`](../../README.md) for the corpus-wide provenance note.
