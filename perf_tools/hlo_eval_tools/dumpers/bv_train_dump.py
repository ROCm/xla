"""Dump a big_vision training-step HLO at a given device count.

Covers the `vision_diffusion/` and `multimodal/` models drawn from
google-research/big_vision. The step is forward, loss, `jax.grad`, optax update,
with randomly-initialised weights and a synthetic batch -- all the corpus needs
(see the README's provenance note).

Each model's shapes are recovered from its checked-in 1-GPU training module; the
`MODELS` table below records what was read out of each one.

Environment:

    pip install jax==0.10.2 jaxlib==0.10.2 flax==0.12.7 optax==0.2.8 \
        einops ml-collections absl-py
    git clone https://github.com/google-research/big_vision
    # run with PYTHONPATH=<big_vision checkout>

Usage:  python bv_train_dump.py <model> <num_devices> <out_dir>
"""

import os
import sys

# Run under `python -I` (the HLO corpus is dumped from third-party model code),
# which drops the script directory from sys.path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _fsdp_common  # noqa: E402

# Point this at a google-research/big_vision checkout. Set here rather than via
# PYTHONPATH because the dumpers run under `python -I`.
BIG_VISION = os.environ.get("BIG_VISION_PATH", "")
if BIG_VISION:
    sys.path.insert(0, BIG_VISION)


# model -> (batch, image resolution, num_classes, big_vision variant)
# vit: img f32[32,224,224,3], labels s32[32], widths 768/3072 and 12 heads =
# ViT-B/16 with 1000 classes, encoder unscanned.
MODELS = {
    # img f32[32,224,224,3], labels s32[32]; widths 768/3072, 12 heads, 1000
    # classes = ViT-B/16.
    "vit": dict(batch=32, res=224, classes=1000, variant="B/16", kind="vit"),
    # same batch; widths 768/3072 with 384/196 token-mixing dims = Mixer-B/16.
    "mlp_mixer": dict(batch=32, res=224, classes=1000, variant="B/16",
                      kind="mlp_mixer"),
    # same batch; final width 2048 and depth 50 = BiT ResNetV2-50. This one
    # trains with momentum SGD, not adamw: its committed module traces
    # optax/transforms/_accumulation.py and carries exactly one optimizer
    # state per parameter rather than adam's mu + nu.
    "resnet50": dict(batch=32, res=224, classes=1000, depth=50, width=1,
                     kind="bit", opt="sgd"),
}


# The two_towers trio: img f32[16,224,224,3], txt s32[16,64], widths 768/3072
# (ViT-B/16 + text transformer B), vocab 32000. clip and lit carry only the
# temperature `t`; siglip adds the sigmoid `b`, which is why its committed
# module has 3 more entry parameters. lit locks the image tower, which is why
# its op count is lower than clip's for the same parameter tree.
_TOWERS = dict(batch=16, res=224, txt_len=64, vocab=32000, out_dim=768,
               kind="two_towers")
MODELS.update({
    "clip": dict(_TOWERS, loss="softmax"),
    "lit": dict(_TOWERS, loss="softmax", lock_image=True),
    "siglip": dict(_TOWERS, loss="sigmoid", bias_init=-10.0),
    # img f32[8,224,224,3], text s32[8,64]; widths 512/2048 and vocab 32000
    # are cappa's own defaults.
    # img f32[2,224,224,3], text/mask_ar s32[2,32]; ViT-B image tower plus
    # gemma_2b (18 scanned layers, width 2048, mlp 16384, vocab 256000).
    "paligemma": dict(batch=2, res=224, txt_len=32, kind="paligemma"),
    "cappa": dict(batch=8, res=224, txt_len=64, vocab=32000, emb=512,
                  mlp=2048, heads=8, kind="cappa"),
})


def make_opt(spec, optax):
    if spec.get("opt") == "sgd":
        return optax.sgd(0.1, momentum=0.9)
    return optax.adamw(1e-4)


def build(spec):
    if spec["kind"] == "vit":
        from big_vision.models import vit

        return vit.Model(num_classes=spec["classes"], variant=spec["variant"])
    if spec["kind"] == "mlp_mixer":
        from big_vision.models import mlp_mixer

        return mlp_mixer.Model(
            num_classes=spec["classes"], variant=spec["variant"]
        )
    if spec["kind"] == "bit":
        from big_vision.models import bit_paper

        return bit_paper.Model(
            num_classes=spec["classes"], depth=spec["depth"],
            width=spec["width"],
        )
    if spec["kind"] == "two_towers":
        import ml_collections
        from big_vision.models.proj.image_text import two_towers

        return two_towers.Model(
            # No pool_type override: "tok" would add a `cls` parameter that
            # the committed modules' image towers do not have.
            image=ml_collections.ConfigDict({"variant": "B/16"}),
            text=ml_collections.ConfigDict({"variant": "B",
                                            "vocab_size": spec["vocab"]}),
            out_dim=spec["out_dim"],
            bias_init=spec.get("bias_init"),
        )
    if spec["kind"] == "paligemma":
        import ml_collections
        from big_vision.models.proj.paligemma import paligemma

        return paligemma.Model(
            # pool_type "none" so the image tower hands the LLM a token
            # sequence rather than a pooled vector.
            img=ml_collections.ConfigDict({"variant": "B/16",
                                           "pool_type": "none"}),
            llm=ml_collections.ConfigDict({"variant": "gemma_2b",
                                           "scan": True}),
        )
    if spec["kind"] == "cappa":
        from big_vision.models.proj.cappa import cappa

        return cappa.Model(
            num_heads=spec["heads"], mlp_dim=spec["mlp"], emb_dim=spec["emb"],
            vocab_size=spec["vocab"], seq_len=spec["txt_len"],
        )
    raise ValueError(spec["kind"])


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

    spec = MODELS[model_name]
    model = build(spec)
    b, res = spec["batch"], spec["res"]

    towers = spec["kind"] == "two_towers"
    cappa_like = spec["kind"] == "cappa"
    pali = spec["kind"] == "paligemma"
    img = jax.ShapeDtypeStruct((b, res, res, 3), jnp.float32)
    if pali:
        labels = jax.ShapeDtypeStruct((b, spec["txt_len"]), jnp.int32)
        mask_ar = jax.ShapeDtypeStruct((b, spec["txt_len"]), jnp.int32)
        init_args = (jnp.zeros((b, res, res, 3)),
                     jnp.zeros((b, spec["txt_len"]), jnp.int32),
                     jnp.zeros((b, spec["txt_len"]), jnp.int32))
    elif towers or cappa_like:
        labels = jax.ShapeDtypeStruct((b, spec["txt_len"]), jnp.int32)
        init_args = (jnp.zeros((b, res, res, 3)),
                     jnp.zeros((b, spec["txt_len"]), jnp.int32))
    else:
        labels = jax.ShapeDtypeStruct((b,), jnp.int32)
        init_args = (jnp.zeros((b, res, res, 3)),)

    params = jax.eval_shape(
        lambda: model.init(jax.random.PRNGKey(0), *init_args)["params"]
    )
    opt = make_opt(spec, optax)
    opt_state = jax.eval_shape(opt.init, params)

    def loss_fn(params, img, labels, mask_ar=None):
        if towers:
            if spec.get("lock_image"):
                # lit locks the image tower: no gradient flows into it, which
                # is why its committed module has fewer ops than clip's for an
                # identical parameter tree.
                img_in = jax.lax.stop_gradient(img)
            else:
                img_in = img
            zimg, ztxt, extras = model.apply(
                {"params": params}, img_in, labels
            )
            if spec.get("lock_image"):
                zimg = jax.lax.stop_gradient(zimg)
            logits = zimg @ ztxt.T * extras["t"]
            if spec["loss"] == "sigmoid":
                lbl = 2.0 * jnp.eye(logits.shape[0]) - 1.0
                return -jnp.mean(jax.nn.log_sigmoid(lbl * (logits + extras["b"])))
            tgt = jnp.arange(logits.shape[0])
            return 0.5 * (
                optax.softmax_cross_entropy_with_integer_labels(logits, tgt).mean()
                + optax.softmax_cross_entropy_with_integer_labels(logits.T, tgt).mean()
            )
        if pali:
            logits, _ = model.apply({"params": params}, img, labels, mask_ar)
            return optax.softmax_cross_entropy_with_integer_labels(
                logits, labels
            ).mean()
        if cappa_like:
            # Autoregressive captioning: the decoder is fed a BOS-shifted copy
            # and predicts the original text. The committed module's extra
            # slice/concatenate pair is this shift.
            dec_in = jnp.concatenate(
                [jnp.zeros((labels.shape[0], 1), labels.dtype),
                 labels[:, :-1]], axis=1)
            logits = model.apply({"params": params}, img, dec_in)
        else:
            logits = model.apply({"params": params}, img)
        if isinstance(logits, tuple):
            logits = logits[0]
        return optax.softmax_cross_entropy_with_integer_labels(
            logits, labels
        ).mean()

    def train_step(params, opt_state, img, labels, *rest):
        loss, grads = jax.value_and_grad(loss_fn)(params, img, labels, *rest)
        updates, opt_state = opt.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    args = (params, opt_state, img, labels)
    if pali:
        args = args + (mask_ar,)
    if num_devices == 1:
        lowered = jax.jit(train_step).lower(*args)
    else:
        mesh = Mesh(np.array(jax.devices()[:num_devices]), ("fsdp",))
        p_sh = _fsdp_common.fsdp_shardings(params, mesh, num_devices)
        o_sh = _fsdp_common.fsdp_shardings(opt_state, mesh, num_devices)
        repl = NamedSharding(mesh, P())
        lowered = jax.jit(
            train_step,
            in_shardings=(p_sh, o_sh) + (repl,) * (3 if pali else 2),
            out_shardings=(p_sh, o_sh, repl),
        ).lower(*args)

    lowered.compile()
    print(f"{model_name} train_step lowered on {num_devices} device(s) -> {out}")
    return _fsdp_common.report(out, num_devices)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2]), sys.argv[3]))
