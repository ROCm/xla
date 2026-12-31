# Source — `sdxl`

The **SDXL UNet** (`FlaxUNet2DConditionModel`) from HuggingFace `diffusers`.

| | |
| --- | --- |
| Upstream | [huggingface/diffusers](https://github.com/huggingface/diffusers) `0.35.2`, `diffusers.FlaxUNet2DConditionModel` |
| Lowered with | `jax`/`jaxlib` 0.10.2, `flax` 0.12.7, `optax` 0.2.8, `transformers` |
| Modules | `training/{1,2,4,8}gpu`, `inference/{1,2,4,8}gpu` |

`diffusers` 0.35.2 is the last release with Flax — later versions dropped it.
Weights are randomly initialised and the batch is synthetic: the corpus is
compilation-only, so no checkpoint is involved.

## Model configuration

The SDXL UNet geometry, built explicitly rather than loaded from the Hub:

```python
FlaxUNet2DConditionModel(
    sample_size=64, in_channels=4, out_channels=4,
    block_out_channels=(320, 640, 1280),
    down_block_types=("DownBlock2D", "CrossAttnDownBlock2D",
                      "CrossAttnDownBlock2D"),
    up_block_types=("CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "UpBlock2D"),
    layers_per_block=2, attention_head_dim=(5, 10, 20),
    transformer_layers_per_block=(1, 2, 10),
    cross_attention_dim=2048,
    addition_embed_type="text_time",
    projection_class_embeddings_input_dim=2816,
    addition_time_embed_dim=256,
)
```

The deep third stage (`transformer_layers_per_block=(1, 2, 10)`) and the
`text_time` added conditioning are what distinguish SDXL from
[`../stable_diffusion_1_5`](../stable_diffusion_1_5/SOURCE.md). Unlike that one,
SDXL was dumped in **f32** throughout, not bf16 compute.

## Shapes

`sample f32[1,4,64,64]`, `timesteps s32[1]`, `ehs f32[1,77,2048]`,
`added_text_embeds f32[1,1280]`, `added_time_ids f32[1,6]`,
`noise f32[1,4,64,64]` — batch 1, 64x64 latents, 77 text tokens at width 2048.

## `training/`

The standard denoising objective: predict the sampled noise from the noised
latents, minimise MSE, then an `optax.adamw` update. Multi-GPU is **FSDP**: each
parameter's first N-divisible axis is sharded over the `fsdp` mesh axis.

## `inference/`

The forward pass of the same UNet at the same config and shapes, sharded the
same way.

See [`../../README.md`](../../README.md) for the corpus-wide provenance note.
