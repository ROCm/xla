# Source — `lit`

**LiT** (Locked-image Tuning) — a contrastive dual-encoder whose image tower is
frozen — built from Google Research's `big_vision` `two_towers` model.

| | |
| --- | --- |
| Upstream | [google-research/big_vision](https://github.com/google-research/big_vision), `big_vision.models.proj.image_text.two_towers` |
| Lowered with | `jax`/`jaxlib` 0.10.2, `flax` 0.12.7, `optax` 0.2.8, `einops`, `ml_collections`, `absl-py` |
| Modules | `training/{1,2,4,8}gpu`, `inference/{1,2,4,8}gpu` |

Weights are randomly initialised and the batch is synthetic: the corpus is
compilation-only, so no checkpoint or dataset is involved. `big_vision` is not
on PyPI — clone it and put the checkout on `PYTHONPATH`.

## Model configuration

```python
two_towers.Model(
    image=ConfigDict({"variant": "B/16"}),
    text=ConfigDict({"variant": "B", "vocab_size": 32000}),
    out_dim=768,
)
```

Identical to `clip`'s — the difference is in the step, not the model: **the
image tower is locked**, so no gradient flows through it. That is why this
module's op count is lower than `clip`'s for the same parameter tree. Like
`clip` it carries only the temperature `t`, not a sigmoid bias.

## Shapes

`img f32[16,224,224,3]`, `txt s32[16,64]` — batch 16, 64 text tokens, vocab
32000, widths 768/3072 (ViT-B/16 image tower + a B text transformer).

## `training/`

Forward, softmax contrastive loss, `jax.grad` over the text tower only,
`optax.adamw(1e-4)` update. Multi-GPU is **FSDP**: each parameter's first
N-divisible axis is sharded over the `fsdp` mesh axis.

## `inference/`

The forward pass of the same model at the same config and shapes, sharded the
same way.

## The `two_towers` trio

The other two are
[`../../vision_diffusion/clip`](../../vision_diffusion/clip/SOURCE.md) (softmax
loss, both towers trained) and [`../siglip`](../siglip/SOURCE.md) (sigmoid
loss).

See [`../../README.md`](../../README.md) for the corpus-wide provenance note.
