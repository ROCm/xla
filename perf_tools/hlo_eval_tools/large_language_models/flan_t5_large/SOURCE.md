# Source — `flan_t5_large`

HuggingFace Transformers **Flax FLAN-T5 Large**
(`FlaxT5ForConditionalGeneration`) — one of the two `large_language_models/`
entries that are HF Flax rather than MaxText, and the only encoder-decoder in
the corpus.

| | |
| --- | --- |
| Upstream | [huggingface/transformers](https://github.com/huggingface/transformers) `4.57.6`, `transformers.models.t5.modeling_flax_t5.FlaxT5ForConditionalGeneration` |
| Lowered with | `jax`/`jaxlib` 0.10.2, `flax` 0.12.7, `optax` 0.2.8 (deps resolved as of 2026-07-09) |
| Modules | `training/{1,2,4,8}gpu` (`jit_train_step`), `inference/{1,2,4,8}gpu` (`jit_predict_step`) |

`transformers` 4.x is required: v5 dropped Flax.

## Model configuration

`T5Config` built explicitly rather than loaded from the Hub — no checkpoint is
needed, since the corpus is compilation-only and the weights are randomly
initialised:

```python
T5Config(vocab_size=32128, d_model=1024, d_kv=64, d_ff=2816,
         num_layers=24, num_decoder_layers=24, num_heads=16,
         relative_attention_num_buckets=32, feed_forward_proj="gated-gelu",
         tie_word_embeddings=False, use_cache=False)
```

`gated-gelu` with `d_ff` 2816 and untied embeddings is what makes this FLAN-T5
Large rather than the original T5 Large.

## Shapes

Batch 4, sequence 128, f32 throughout. The batch is synthetic.

## `training/`

Forward, cross-entropy, `jax.grad`, `optax` update, as one `jit_train_step`.
Multi-GPU is **FSDP**: each parameter's first N-divisible axis is sharded over
the `fsdp` mesh axis.

Dropout is live in this step, so it takes an explicit rng — the module has a
`drng: u32[2]` entry parameter and traces `flax/linen/stochastic.py`. The
corpus's other HF model, [`../gpt_j_6b`](../gpt_j_6b/SOURCE.md), does not.

## `inference/`

The forward/serving step (`jit_predict_step`) of the same model at the same
config, sharded the same way.

See [`../../README.md`](../../README.md) for the corpus-wide provenance note.
