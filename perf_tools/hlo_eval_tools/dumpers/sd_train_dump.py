"""Dump a diffusers Flax UNet training-step HLO at a given device count.

Covers `vision_diffusion/stable_diffusion_1_5` and `vision_diffusion/sdxl`.
The step is the standard denoising objective: predict the sampled noise from
the noised latents and minimise MSE, then an optax adamw update. Weights are
random and the batch synthetic, which is all the corpus needs.

Shapes come from the checked-in 1-GPU training modules:

  stable_diffusion_1_5  latents f32[2,4,64,64], timesteps s32[2],
                        encoder_hidden_states f32[2,77,768], noise f32[2,4,64,64]
  sdxl                  sample f32[1,4,64,64], timesteps s32[1],
                        ehs f32[1,77,2048], added_text_embeds f32[1,1280],
                        added_time_ids f32[1,6], noise f32[1,4,64,64]

Environment (diffusers dropped Flax after 0.35):

    pip install jax==0.10.2 jaxlib==0.10.2 flax==0.12.7 optax==0.2.8 \
        diffusers==0.35.2 transformers

Usage:  python sd_train_dump.py <model> <num_devices> <out_dir>
"""

import os
import sys

# Run under `python -I` (the HLO corpus is dumped from third-party model code),
# which drops the script directory from sys.path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _fsdp_common  # noqa: E402

MODELS = {
    "stable_diffusion_1_5": dict(
        batch=2, latent=64, cross_dim=768, sdxl=False,
        block_out_channels=(320, 640, 1280, 1280),
        down=("CrossAttnDownBlock2D", "CrossAttnDownBlock2D",
              "CrossAttnDownBlock2D", "DownBlock2D"),
        up=("UpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D",
            "CrossAttnUpBlock2D"),
        layers_per_block=2, attention_head_dim=8,
        # The committed module has 2753 convert ops to a pure-f32 run's 9:
        # SD1.5 was dumped with bf16 compute (params stay f32). SDXL was not.
        dtype="bfloat16",
    ),
    "sdxl": dict(
        batch=1, latent=64, cross_dim=2048, sdxl=True,
        block_out_channels=(320, 640, 1280),
        down=("DownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D"),
        up=("CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "UpBlock2D"),
        layers_per_block=2, attention_head_dim=(5, 10, 20),
        transformer_layers_per_block=(1, 2, 10),
        addition_embed_type="text_time",
        projection_class_embeddings_input_dim=2816,
        addition_time_embed_dim=256,
    ),
}


def main(model_name: str, num_devices: int, out_dir: str) -> int:
    if model_name not in MODELS:
        print(f"unknown model {model_name!r}; known: {sorted(MODELS)}")
        return 2
    out = _fsdp_common.setup_dump(out_dir, num_devices)

    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from diffusers import FlaxUNet2DConditionModel
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    spec = MODELS[model_name]
    b, lat = spec["batch"], spec["latent"]

    kw = dict(
        sample_size=lat,
        in_channels=4,
        out_channels=4,
        down_block_types=spec["down"],
        up_block_types=spec["up"],
        block_out_channels=spec["block_out_channels"],
        layers_per_block=spec["layers_per_block"],
        attention_head_dim=spec["attention_head_dim"],
        cross_attention_dim=spec["cross_dim"],
    )
    if spec.get("dtype") == "bfloat16":
        kw["dtype"] = jnp.bfloat16
    for k in ("transformer_layers_per_block", "addition_embed_type",
              "projection_class_embeddings_input_dim",
              "addition_time_embed_dim"):
        if k in spec:
            kw[k] = spec[k]

    model = FlaxUNet2DConditionModel(**kw)

    latents = jax.ShapeDtypeStruct((b, 4, lat, lat), jnp.float32)
    timesteps = jax.ShapeDtypeStruct((b,), jnp.int32)
    ehs = jax.ShapeDtypeStruct((b, 77, spec["cross_dim"]), jnp.float32)
    noise = jax.ShapeDtypeStruct((b, 4, lat, lat), jnp.float32)
    text_embeds = jax.ShapeDtypeStruct((b, 1280), jnp.float32)
    time_ids = jax.ShapeDtypeStruct((b, 6), jnp.float32)

    params = jax.eval_shape(
        lambda: model.init_weights(jax.random.PRNGKey(0))
    )
    opt = optax.adamw(1e-4)
    opt_state = jax.eval_shape(opt.init, params)

    def apply(params, latents, timesteps, ehs, extra):
        if spec["sdxl"]:
            return model.apply(
                {"params": params}, latents, timesteps, ehs,
                added_cond_kwargs={"text_embeds": extra[0],
                                   "time_ids": extra[1]},
            ).sample
        return model.apply({"params": params}, latents, timesteps, ehs).sample

    def loss_fn(params, latents, timesteps, ehs, noise, *extra):
        pred = apply(params, latents, timesteps, ehs, extra)
        return jnp.mean((pred - noise) ** 2)

    def train_step(params, opt_state, latents, timesteps, ehs, noise, *extra):
        loss, grads = jax.value_and_grad(loss_fn)(
            params, latents, timesteps, ehs, noise, *extra
        )
        updates, opt_state = opt.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    args = (params, opt_state, latents, timesteps, ehs, noise)
    if spec["sdxl"]:
        args = args + (text_embeds, time_ids)
    n_repl = len(args) - 2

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
