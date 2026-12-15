"""Dump a HuggingFace Flax LLM training-step HLO.

Covers the two `large_language_models/` models that are HF Flax rather than
MaxText. The step is the usual one: forward, next-token cross-entropy, `jax.grad`,
optax update -- weights are randomly initialised and the batch is synthetic,
which is all the corpus needs (see the README's provenance note).

The shapes and the model config are recovered from the checked-in module
`large_language_models/gpt_j_6b/training/module_0228.jit_train_step.before_optimizations.txt`:
`ids: s32[4,128]`, f32 throughout, and a leading-dimension histogram of
{4096: 681, 16384: 168, 50400: 6} that pins GPT-J 6B exactly (28 layers,
n_embd 4096, n_inner 16384, vocab 50400, `lm_head` with bias).

Environment (matching the corpus, which resolved deps as of 2026-07-09):

    pip install jax==0.10.2 jaxlib==0.10.2 flax==0.12.7 optax==0.2.8 \
        transformers==4.57.6

transformers 4.x is required: v5 dropped Flax.

Usage:  python hf_llm_train_dump.py <model> <num_devices> <out_dir>
        model = gpt_j_6b
"""

import os
import sys

# Run under `python -I` (the HLO corpus is dumped from third-party model code),
# which drops the script directory from sys.path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _fsdp_common  # noqa: E402

BATCH = 4
SEQ = 128


def build_gpt_j_6b():
    from transformers import GPTJConfig
    from transformers.models.gptj.modeling_flax_gptj import FlaxGPTJForCausalLM

    cfg = GPTJConfig(
        vocab_size=50400,
        n_positions=2048,
        n_embd=4096,
        n_layer=28,
        n_head=16,
        n_inner=16384,
        rotary_dim=64,
        use_cache=False,
    )
    return FlaxGPTJForCausalLM(cfg, input_shape=(BATCH, SEQ), _do_init=False)


def build_flan_t5_large():
    from transformers import T5Config
    from transformers.models.t5.modeling_flax_t5 import (
        FlaxT5ForConditionalGeneration,
    )

    cfg = T5Config(
        vocab_size=32128,
        d_model=1024,
        d_kv=64,
        d_ff=2816,
        num_layers=24,
        num_decoder_layers=24,
        num_heads=16,
        relative_attention_num_buckets=32,
        feed_forward_proj="gated-gelu",
        tie_word_embeddings=False,
        use_cache=False,
    )
    return FlaxT5ForConditionalGeneration(cfg, input_shape=(BATCH, SEQ), _do_init=False)


MODELS = {
    "gpt_j_6b": build_gpt_j_6b,
    "flan_t5_large": build_flan_t5_large,
}

# flan_t5_large runs with dropout live, so its step takes an explicit rng; the
# committed module has a `drng: u32[2]` entry parameter and traces
# flax/linen/stochastic.py. gpt_j_6b's does not.
NEEDS_DROPOUT_RNG = {"flan_t5_large"}
IS_ENCODER_DECODER = {"flan_t5_large"}


def main(model_name: str, num_devices: int, out_dir: str) -> int:
    if model_name not in MODELS:
        print(f"unknown model {model_name!r}; known: {sorted(MODELS)}")
        return 2
    out = _fsdp_common.setup_dump(out_dir, num_devices)

    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    # transformers 4.57's Flax T5 still calls jnp.clip(a_min=, a_max=), which
    # jax dropped before 0.10.2 in favour of min=/max=. Same semantics, so map
    # the old spelling across rather than pinning a different transformers.
    _clip = jnp.clip

    def clip_comat(x, a_min=None, a_max=None, **kw):
        if a_min is not None:
            kw.setdefault("min", a_min)
        if a_max is not None:
            kw.setdefault("max", a_max)
        return _clip(x, **kw)

    jnp.clip = clip_comat

    model = MODELS[model_name]()
    enc_dec = model_name in IS_ENCODER_DECODER

    # eval_shape so the parameter tree is never actually allocated.
    params = jax.eval_shape(
        lambda: model.init_weights(jax.random.PRNGKey(0), (BATCH, SEQ))
    )
    opt = optax.adamw(1e-4)
    opt_state = jax.eval_shape(opt.init, params)
    ids = jax.ShapeDtypeStruct((BATCH, SEQ), jnp.int32)
    dec = jax.ShapeDtypeStruct((BATCH, SEQ), jnp.int32)
    drng = jax.ShapeDtypeStruct((2,), jnp.uint32)

    def loss_fn(params, ids, dec, drng):
        if enc_dec:
            logits = model(
                ids,
                decoder_input_ids=dec,
                params=params,
                train=True,
                dropout_rng=drng,
            )[0]
            return optax.softmax_cross_entropy_with_integer_labels(
                logits, dec
            ).mean()
        logits = model(ids, params=params, train=True, dropout_rng=None)[0]
        return optax.softmax_cross_entropy_with_integer_labels(
            logits[:, :-1], ids[:, 1:]
        ).mean()

    def _step(params, opt_state, ids, dec, drng):
        # The loss is returned, not just used for the gradient: the committed
        # module's result tuple ends in a scalar f32, and keeping it alive is
        # what stops the forward log_softmax being folded into the backward.
        loss, grads = jax.value_and_grad(loss_fn)(params, ids, dec, drng)
        updates, opt_state = opt.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    # The jitted function's name becomes the dumped module's name, so both
    # branches must be called train_step to match the corpus convention.
    if enc_dec:
        train_step = _step
        args, n_repl = (params, opt_state, ids, dec, drng), 3
    else:
        # Decoder-only: no separate decoder input and no dropout rng.
        def train_step(params, opt_state, ids):
            return _step(params, opt_state, ids, ids, None)

        args, n_repl = (params, opt_state, ids), 1

    if num_devices == 1:
        lowered = jax.jit(train_step).lower(*args)
    else:
        mesh = Mesh(np.array(jax.devices()[:num_devices]), ("fsdp",))
        p_sh = _fsdp_common.fsdp_shardings(params, mesh, num_devices)
        o_sh = _fsdp_common.fsdp_shardings(opt_state, mesh, num_devices)
        repl = NamedSharding(mesh, P())
        lowered = jax.jit(
            train_step,
            in_shardings=(p_sh, o_sh) + (repl,) * n_repl,
            out_shardings=(p_sh, o_sh, repl),
        ).lower(*args)

    lowered.compile()
    print(f"{model_name} train_step lowered on {num_devices} device(s) -> {out}")
    return _fsdp_common.report(out, num_devices)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2]), sys.argv[3]))
