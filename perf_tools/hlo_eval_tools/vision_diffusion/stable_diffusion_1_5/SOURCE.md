# Source — `stable_diffusion_1_5`

The **Stable Diffusion v1.5 UNet** (`FlaxUNet2DConditionModel`) from HuggingFace
`diffusers`, plus its pipeline.

| | |
| --- | --- |
| Upstream | [huggingface/diffusers](https://github.com/huggingface/diffusers) `0.35.2`, `diffusers.FlaxUNet2DConditionModel` |
| Lowered with | `jax`/`jaxlib` 0.10.2, `flax` 0.12.7, `optax` 0.2.8, `transformers` |
| Modules | `training/{1,2,4,8}gpu`, `inference/{1,2,4,8}gpu` |

`diffusers` 0.35.2 is the last release with Flax — later versions dropped it.
Weights are randomly initialised and the batch is synthetic: the corpus is
compilation-only, so no checkpoint is involved.

## Model configuration

The SD v1.x UNet geometry, built explicitly rather than loaded from the Hub:

```python
FlaxUNet2DConditionModel(
    sample_size=64, in_channels=4, out_channels=4,
    block_out_channels=(320, 640, 1280, 1280),
    down_block_types=("CrossAttnDownBlock2D", "CrossAttnDownBlock2D",
                      "CrossAttnDownBlock2D", "DownBlock2D"),
    up_block_types=("UpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D",
                    "CrossAttnUpBlock2D"),
    layers_per_block=2, attention_head_dim=8,
    cross_attention_dim=768, dtype=jnp.bfloat16,
)
```

**`dtype=bfloat16`**: the committed modules are bf16 throughout — the UNet
parameters and the optimizer state are bf16, and only the data inputs are f32.
A pure-f32 run instead has 9 convert ops where the committed training module has
2753. [`../sdxl`](../sdxl/SOURCE.md) was *not* dumped this way; it is f32
throughout.

## `training/` — the UNet alone (`jit_sd_train_step`)

`latents f32[2,4,64,64]`, `timesteps s32[2]`,
`encoder_hidden_states f32[2,77,768]`, `noise f32[2,4,64,64]` — batch 2, 64x64
latents, 77 CLIP text tokens at width 768. The text encoder is *not* in this
module; the prompt enters already encoded.

The standard denoising objective: predict the sampled noise from the noised
latents, minimise MSE, then an `optax.adamw` update. Multi-GPU is **FSDP**: each
parameter's first N-divisible axis is sharded over the `fsdp` mesh axis.

## `inference/` — `1gpu` and `2/4/8gpu` are **different programs**

This is the one model in the corpus whose inference leaves are not one program
partitioned four ways. Nothing but the 1-GPU number can be compared with the
others, in either direction.

**`1gpu` is the whole pipeline** (`jit__fun`): the end-to-end Flax
`StableDiffusionPipeline`, `s32[1,1,77]` token ids in and `f16[1,1,512,512,3]`
decoded image out, with the CLIP text encoder (vocab 49408, width 768), the
UNet and the VAE decoder all in one module — 1028 entry parameters against the
training step's 686 UNet tensors. The denoising loop is a rolled `while`, not
unrolled. Every parameter carries a leading `1` axis, because the Flax pipeline
runs under `pmap`-style replication.

**`2/4/8gpu` are the UNet alone** (`jit_predict_step`): 689 entry parameters,
output `f32[2,4,64,64]` — the predicted noise, not an image — carrying Shardy
annotations and `num_partitions=N` like every other multi-GPU leaf in the
corpus. These *are* the forward pass of the training module above.

See [`../../README.md`](../../README.md) for the corpus-wide provenance note.
