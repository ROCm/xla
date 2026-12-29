# Source — `gpt_j_6b`

HuggingFace Transformers **Flax GPT-J 6B** (`FlaxGPTJForCausalLM`) — one of the
two `large_language_models/` entries that are HF Flax rather than MaxText.

| | |
| --- | --- |
| Upstream | [huggingface/transformers](https://github.com/huggingface/transformers) `4.57.6`, `transformers.models.gptj.modeling_flax_gptj.FlaxGPTJForCausalLM` |
| Lowered with | `jax`/`jaxlib` 0.10.2, `flax` 0.12.7, `optax` 0.2.8 (deps resolved as of 2026-07-09) |
| Modules | `training/{1,2,4,8}gpu`, `inference/{1,2,4,8}gpu` |

`transformers` 4.x is required: v5 dropped Flax.

## Model configuration

`GPTJConfig` built explicitly rather than loaded from the Hub — no checkpoint is
needed, since the corpus is compilation-only and the weights are randomly
initialised:

```python
GPTJConfig(vocab_size=50400, n_positions=2048, n_embd=4096, n_layer=28,
           n_head=16, n_inner=16384, rotary_dim=64, use_cache=False)
```

That is stock GPT-J 6B: 28 layers, `n_embd` 4096, `n_inner` 16384, vocab 50400,
`lm_head` with bias.

## Shapes

`ids: s32[4,128]` — batch 4, sequence 128 — f32 throughout. The batch is
synthetic.

## `training/`

Forward, next-token cross-entropy, `jax.grad`, `optax` update, as one
`jit_train_step`. Multi-GPU is **FSDP**: each parameter's first N-divisible axis
is sharded over the `fsdp` mesh axis.

This leaf is already at batch 4x128 with a maximum allocation of 803 MiB, so it
is pure resident state — none of the MaxText memory knobs apply to it.

## `inference/`

The forward/serving step of the same model at the same config, sharded the same
way.

See [`../../README.md`](../../README.md) for the corpus-wide provenance note.
