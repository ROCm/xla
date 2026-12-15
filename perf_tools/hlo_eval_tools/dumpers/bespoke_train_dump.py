"""Dump the training-step HLO for the corpus models with no upstream reference.

`vision_diffusion/{imagenette,dit,efficientnet,detr}` were dumped from compact
flax implementations that lived only in the original dumping container
(`/root/hlo_dump/resnet_model.py`, `dit_model.py`, ...) and were never checked
in. The README notes they "have no canonical JAX/Flax reference in the source
stack". The implementations here are reconstructed from each committed module's
parameter shapes and verified by comparing opcode histograms.

What the committed modules pin down:

  imagenette   images f32[32,224,224,3], labels s32[32], BatchNorm state, and
               momentum SGD (optax/transforms/_accumulation.py). 16 3x3 convs
               and 3 1x1 downsample convs, head bias [10] => ResNet-18, 10
               classes.
  dit          x f32[8,4,32,32], t f32[8], y s32[8], noise f32[8,4,32,32];
               width 768, depth 12, mlp 3072, and 4608 = 6*768 adaLN
               modulation => DiT-B/2 on 32x32x4 latents. adamw.
  efficientnet img f32[32,224,224,3], labels s32[32], BatchNorm state; channel
               widths 1152/672/480/240/192/144 => EfficientNet-B0. adamw.
  detr         img f32[4,224,224,3], tgt_cls s32[4,100], tgt_box f32[4,100,4];
               256 hidden, 8 heads, 2048 FFN, 100 queries. adamw.

Usage:  python bespoke_train_dump.py <model> <num_devices> <out_dir>
"""

import os
import sys
from functools import partial
from typing import Any, Sequence

# Run under `python -I`, which drops the script directory from sys.path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _fsdp_common  # noqa: E402

import flax.linen as nn  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402


class BasicBlock(nn.Module):
    filters: int
    strides: tuple
    norm: Any

    @nn.compact
    def __call__(self, x):
        residual = x
        y = nn.Conv(self.filters, (3, 3), self.strides, padding=[(1, 1), (1, 1)],
                    use_bias=False)(x)
        y = self.norm()(y)
        y = nn.relu(y)
        y = nn.Conv(self.filters, (3, 3), (1, 1), padding=[(1, 1), (1, 1)],
                    use_bias=False)(y)
        y = self.norm()(y)
        if residual.shape != y.shape:
            residual = nn.Conv(self.filters, (1, 1), self.strides,
                               use_bias=False)(residual)
            residual = self.norm()(residual)
        return nn.relu(residual + y)


class ResNet18(nn.Module):
    num_classes: int = 10
    stage_sizes: Sequence[int] = (2, 2, 2, 2)
    filters: int = 64

    @nn.compact
    def __call__(self, x, train: bool = True):
        norm = partial(nn.BatchNorm, use_running_average=not train,
                       momentum=0.9, epsilon=1e-5)
        x = nn.Conv(self.filters, (7, 7), (2, 2),
                    padding=[(3, 3), (3, 3)], use_bias=False)(x)
        x = norm()(x)
        x = nn.relu(x)
        x = nn.max_pool(x, (3, 3), strides=(2, 2), padding=((1, 1), (1, 1)))
        for i, n in enumerate(self.stage_sizes):
            for j in range(n):
                strides = (2, 2) if i > 0 and j == 0 else (1, 1)
                x = BasicBlock(self.filters * 2 ** i, strides, norm)(x)
        x = jnp.mean(x, axis=(1, 2))
        return nn.Dense(self.num_classes)(x)


def _modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


class DiTBlock(nn.Module):
    """DiT block: adaLN-Zero modulation, MHA, MLP. LayerNorms are non-affine,
    which is why the committed module has no LN scale/bias parameters."""
    hidden: int
    heads: int
    mlp: int

    @nn.compact
    def __call__(self, x, c):
        mod = nn.Dense(6 * self.hidden)(nn.silu(c))
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = jnp.split(mod, 6, -1)
        h = nn.LayerNorm(use_scale=False, use_bias=False)(x)
        h = _modulate(h, shift_a, scale_a)
        h = nn.MultiHeadDotProductAttention(num_heads=self.heads)(h, h)
        x = x + gate_a[:, None] * h
        h = nn.LayerNorm(use_scale=False, use_bias=False)(x)
        h = _modulate(h, shift_m, scale_m)
        h = nn.Dense(self.mlp)(h)
        h = nn.gelu(h, approximate=True)
        h = nn.Dense(self.hidden)(h)
        return x + gate_m[:, None] * h


class TimestepEmbedder(nn.Module):
    hidden: int

    @nn.compact
    def __call__(self, t):
        half = self.hidden // 2
        freqs = jnp.exp(-jnp.log(10000.0) * jnp.arange(half) / half)
        a = t[:, None] * freqs[None]
        emb = jnp.concatenate([jnp.cos(a), jnp.sin(a)], axis=-1)
        emb = nn.Dense(self.hidden)(emb)
        return nn.Dense(self.hidden)(nn.silu(emb))


class DiT(nn.Module):
    """DiT-B/2 over 4x32x32 latents, reconstructed from the committed module."""
    hidden: int = 768
    depth: int = 12
    heads: int = 12
    mlp: int = 3072
    patch: int = 2
    in_ch: int = 4
    classes: int = 1000

    @nn.compact
    def __call__(self, x, t, y):
        x = jnp.transpose(x, (0, 2, 3, 1))           # NCHW -> NHWC
        x = nn.Conv(self.hidden, (self.patch, self.patch),
                    strides=(self.patch, self.patch), name="patch_embed")(x)
        b, h, w, c = x.shape
        x = x.reshape(b, h * w, c)
        x = x + self.param("pos_embed", nn.initializers.normal(0.02),
                           (1, h * w, self.hidden))
        cond = TimestepEmbedder(self.hidden)(t)
        cond = cond + nn.Embed(self.classes + 1, self.hidden)(y)
        for i in range(self.depth):
            x = DiTBlock(self.hidden, self.heads, self.mlp,
                         name=f"block{i}")(x, cond)
        mod = nn.Dense(2 * self.hidden)(nn.silu(cond))
        shift, scale = jnp.split(mod, 2, -1)
        x = _modulate(nn.LayerNorm(use_scale=False, use_bias=False)(x),
                      shift, scale)
        x = nn.Dense(self.patch * self.patch * self.in_ch)(x)
        x = x.reshape(b, h, w, self.patch, self.patch, self.in_ch)
        x = jnp.einsum("bhwpqc->bchpwq", x)
        return x.reshape(b, self.in_ch, h * self.patch, w * self.patch)



class SE(nn.Module):
    """Squeeze-excite, reduction 0.25 of the block's *input* channels
    (MBConv_0 has SE 32 -> 8 in the committed module)."""
    reduced: int
    expanded: int

    @nn.compact
    def __call__(self, x):
        se = jnp.mean(x, axis=(1, 2), keepdims=True)
        se = nn.Conv(self.reduced, (1, 1))(se)
        se = nn.silu(se)
        se = nn.Conv(self.expanded, (1, 1))(se)
        return x * nn.sigmoid(se)


class MBConv(nn.Module):
    in_ch: int
    out_ch: int
    kernel: int
    strides: int
    expand: int
    norm: Any

    @nn.compact
    def __call__(self, x):
        residual = x
        h = x
        exp = self.in_ch * self.expand
        if self.expand != 1:
            h = nn.Conv(exp, (1, 1), use_bias=False)(h)
            h = self.norm()(h)
            h = nn.silu(h)
        pad = self.kernel // 2
        h = nn.Conv(exp, (self.kernel, self.kernel), (self.strides,) * 2,
                    padding=[(pad, pad), (pad, pad)],
                    feature_group_count=exp, use_bias=False)(h)
        h = self.norm()(h)
        h = nn.silu(h)
        h = SE(max(1, self.in_ch // 4), exp)(h)
        h = nn.Conv(self.out_ch, (1, 1), use_bias=False)(h)
        h = self.norm()(h)
        if self.strides == 1 and self.in_ch == self.out_ch:
            h = h + residual
        return h


# EfficientNet-B0: (kernel, strides, expand, in, out, repeats)
_B0 = [(3, 1, 1, 32, 16, 1), (3, 2, 6, 16, 24, 2), (5, 2, 6, 24, 40, 2),
       (3, 2, 6, 40, 80, 3), (5, 1, 6, 80, 112, 3), (5, 2, 6, 112, 192, 4),
       (3, 1, 6, 192, 320, 1)]


class EfficientNetB0(nn.Module):
    num_classes: int = 1000

    @nn.compact
    def __call__(self, x, train: bool = True):
        norm = partial(nn.BatchNorm, use_running_average=not train,
                       momentum=0.99, epsilon=1e-3)
        x = nn.Conv(32, (3, 3), (2, 2), padding=[(1, 1), (1, 1)],
                    use_bias=False)(x)
        x = nn.silu(norm()(x))
        for k, st, ex, cin, cout, rep in _B0:
            for i in range(rep):
                x = MBConv(cin if i == 0 else cout, cout, k,
                           st if i == 0 else 1, ex, norm)(x)
        x = nn.Conv(1280, (1, 1), use_bias=False)(x)
        x = nn.silu(norm()(x))
        x = jnp.mean(x, axis=(1, 2))
        return nn.Dense(self.num_classes)(x)



def _sine_pos_2d(h, w, c):
    """Fixed 2D sinusoidal position embedding, flattened to (h*w, c)."""
    half = c // 2
    freqs = jnp.exp(-jnp.log(10000.0) * jnp.arange(half // 2) / (half // 2))
    ys = jnp.arange(h)[:, None, None] * freqs[None, None]
    xs = jnp.arange(w)[None, :, None] * freqs[None, None]
    pe = jnp.concatenate(
        [jnp.sin(ys).repeat(w, axis=1), jnp.cos(ys).repeat(w, axis=1),
         jnp.sin(xs).repeat(h, axis=0), jnp.cos(xs).repeat(h, axis=0)],
        axis=-1,
    )
    return pe.reshape(h * w, -1)[:, :c]


class DetrBackbone(nn.Module):
    """Five stride-2 conv+BN stages, 3->64->128->256->512->512, as the
    committed module's Backbone_0 shows (not a ResNet)."""
    norm: Any

    @nn.compact
    def __call__(self, x):
        for ch in (64, 128, 256, 512, 512):
            x = nn.Conv(ch, (3, 3), (2, 2), padding=[(1, 1), (1, 1)],
                        use_bias=False)(x)
            x = nn.relu(self.norm()(x))
        return x


class EncoderLayer(nn.Module):
    hidden: int
    heads: int
    ffn: int

    @nn.compact
    def __call__(self, x):
        h = nn.MultiHeadDotProductAttention(num_heads=self.heads)(x, x)
        x = nn.LayerNorm()(x + h)
        h = nn.Dense(self.ffn)(x)
        h = nn.Dense(self.hidden)(nn.relu(h))
        return nn.LayerNorm()(x + h)


class DecoderLayer(nn.Module):
    hidden: int
    heads: int
    ffn: int

    @nn.compact
    def __call__(self, q, mem):
        h = nn.MultiHeadDotProductAttention(num_heads=self.heads)(q, q)
        q = nn.LayerNorm()(q + h)
        h = nn.MultiHeadDotProductAttention(num_heads=self.heads)(q, mem)
        q = nn.LayerNorm()(q + h)
        h = nn.Dense(self.ffn)(q)
        h = nn.Dense(self.hidden)(nn.relu(h))
        return nn.LayerNorm()(q + h)


class DETR(nn.Module):
    hidden: int = 256
    heads: int = 8
    ffn: int = 2048
    layers: int = 6
    queries: int = 100
    classes: int = 92

    @nn.compact
    def __call__(self, img, train: bool = True):
        norm = partial(nn.BatchNorm, use_running_average=not train,
                       momentum=0.9, epsilon=1e-5)
        feats = DetrBackbone(norm)(img)
        x = nn.Conv(self.hidden, (1, 1))(feats)
        b, h, w, c = x.shape
        mem = x.reshape(b, h * w, c)
        # DETR's fixed 2D sine positional encoding: it adds no parameters,
        # which is why the committed module matches on parameter count while
        # carrying sine/cosine/iota ops that a version without it lacks.
        mem = mem + _sine_pos_2d(h, w, c)[None]
        for i in range(self.layers):
            mem = EncoderLayer(self.hidden, self.heads, self.ffn)(mem)
        q = self.param("query_embed", nn.initializers.normal(1.0),
                       (self.queries, self.hidden))
        q = jnp.broadcast_to(q[None], (b, self.queries, self.hidden))
        # Class head is created before the box MLP: the committed module has
        # Dense_0 -> 92 and Dense_1/2/3 forming the 256,256,4 box head.
        cls_head = nn.Dense(self.classes)
        box1, box2, box3 = (nn.Dense(self.hidden), nn.Dense(self.hidden),
                            nn.Dense(4))
        for i in range(self.layers):
            q = DecoderLayer(self.hidden, self.heads, self.ffn)(q, mem)
        logits = cls_head(q)
        boxes = nn.sigmoid(box3(nn.relu(box2(nn.relu(box1(q))))))
        return logits, boxes


MODELS = {
    "imagenette": dict(batch=32, res=224, classes=10, kind="resnet18",
                       opt="sgd"),
    "detr": dict(batch=4, res=224, queries=100, classes=92, kind="detr"),
    "efficientnet": dict(batch=32, res=224, classes=1000, kind="effnet"),
    "dit": dict(batch=8, latent=32, in_ch=4, classes=1000, kind="dit"),
}


def _main_dit(spec, num_devices, out, jax, jnp, np, optax, Mesh,
              NamedSharding, P):
    """DiT trains on the plain denoising objective: predict the sampled noise."""
    b, lat, ch = spec["batch"], spec["latent"], spec["in_ch"]
    model = DiT(classes=spec["classes"], in_ch=ch)

    x = jax.ShapeDtypeStruct((b, ch, lat, lat), jnp.float32)
    t = jax.ShapeDtypeStruct((b,), jnp.float32)
    y = jax.ShapeDtypeStruct((b,), jnp.int32)
    noise = jax.ShapeDtypeStruct((b, ch, lat, lat), jnp.float32)

    params = jax.eval_shape(
        lambda: model.init(jax.random.PRNGKey(0),
                           jnp.zeros((b, ch, lat, lat)),
                           jnp.zeros((b,)),
                           jnp.zeros((b,), jnp.int32))["params"]
    )
    opt = optax.adamw(1e-4)
    opt_state = jax.eval_shape(opt.init, params)

    def loss_fn(params, x, t, y, noise):
        pred = model.apply({"params": params}, x, t, y)
        return jnp.mean((pred - noise) ** 2)

    def train_step(params, opt_state, x, t, y, noise):
        loss, grads = jax.value_and_grad(loss_fn)(params, x, t, y, noise)
        updates, opt_state = opt.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    args = (params, opt_state, x, t, y, noise)
    if num_devices == 1:
        lowered = jax.jit(train_step).lower(*args)
    else:
        mesh = Mesh(np.array(jax.devices()[:num_devices]), ("fsdp",))
        p_sh = _fsdp_common.fsdp_shardings(params, mesh, num_devices)
        o_sh = _fsdp_common.fsdp_shardings(opt_state, mesh, num_devices)
        repl = NamedSharding(mesh, P())
        lowered = jax.jit(
            train_step,
            in_shardings=(p_sh, o_sh, repl, repl, repl, repl),
            out_shardings=(p_sh, o_sh, repl),
        ).lower(*args)

    lowered.compile()
    print(f"dit train_step lowered on {num_devices} device(s) -> {out}")
    return _fsdp_common.report(out, num_devices)


def _main_detr(spec, num_devices, out, jax, jnp, np, optax, Mesh,
               NamedSharding, P):
    """Targets are pre-matched on the host (the README notes DETR's Hungarian
    matching runs host-side), so the graph holds a direct CE + L1 loss."""
    b, res, q = spec["batch"], spec["res"], spec["queries"]
    model = DETR(queries=q, classes=spec["classes"])

    img = jax.ShapeDtypeStruct((b, res, res, 3), jnp.float32)
    tgt_cls = jax.ShapeDtypeStruct((b, q), jnp.int32)
    tgt_box = jax.ShapeDtypeStruct((b, q, 4), jnp.float32)
    step = jax.ShapeDtypeStruct((), jnp.int32)

    variables = jax.eval_shape(
        lambda: model.init(jax.random.PRNGKey(0), jnp.zeros((b, res, res, 3)))
    )
    params, batch_stats = variables["params"], variables["batch_stats"]
    opt = optax.adamw(1e-4)
    opt_state = jax.eval_shape(opt.init, params)

    def loss_fn(params, batch_stats, img, tgt_cls, tgt_box):
        (logits, boxes), updates = model.apply(
            {"params": params, "batch_stats": batch_stats}, img,
            mutable=["batch_stats"],
        )
        ce = optax.softmax_cross_entropy_with_integer_labels(
            logits, tgt_cls
        ).mean()
        l1 = jnp.abs(boxes - tgt_box).mean()
        return ce + l1, updates["batch_stats"]

    def train_step(params, batch_stats, opt_state, step, img, tgt_cls, tgt_box):
        (loss, new_stats), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            params, batch_stats, img, tgt_cls, tgt_box
        )
        updates, opt_state = opt.update(grads, opt_state, params)
        return (optax.apply_updates(params, updates), new_stats, opt_state,
                step + 1, loss)

    args = (params, batch_stats, opt_state, step, img, tgt_cls, tgt_box)
    if num_devices == 1:
        lowered = jax.jit(train_step).lower(*args)
    else:
        mesh = Mesh(np.array(jax.devices()[:num_devices]), ("fsdp",))
        p_sh = _fsdp_common.fsdp_shardings(params, mesh, num_devices)
        b_sh = _fsdp_common.fsdp_shardings(batch_stats, mesh, num_devices)
        o_sh = _fsdp_common.fsdp_shardings(opt_state, mesh, num_devices)
        repl = NamedSharding(mesh, P())
        lowered = jax.jit(
            train_step,
            in_shardings=(p_sh, b_sh, o_sh, repl, repl, repl, repl),
            out_shardings=(p_sh, b_sh, o_sh, repl, repl),
        ).lower(*args)

    lowered.compile()
    print(f"detr train_step lowered on {num_devices} device(s) -> {out}")
    return _fsdp_common.report(out, num_devices)


def main(model_name: str, num_devices: int, out_dir: str) -> int:
    if model_name not in MODELS:
        print(f"unknown model {model_name!r}; known: {sorted(MODELS)}")
        return 2
    out = _fsdp_common.setup_dump(out_dir, num_devices)

    import numpy as np
    import optax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    spec = MODELS[model_name]
    b = spec["batch"]
    if spec["kind"] == "detr":
        return _main_detr(spec, num_devices, out, jax, jnp, np, optax,
                          Mesh, NamedSharding, P)
    if spec["kind"] == "dit":
        return _main_dit(spec, num_devices, out, jax, jnp, np, optax,
                         Mesh, NamedSharding, P)
    res = spec["res"]
    model = (EfficientNetB0(num_classes=spec["classes"])
             if spec["kind"] == "effnet"
             else ResNet18(num_classes=spec["classes"]))

    images = jax.ShapeDtypeStruct((b, res, res, 3), jnp.float32)
    labels = jax.ShapeDtypeStruct((b,), jnp.int32)

    variables = jax.eval_shape(
        lambda: model.init(jax.random.PRNGKey(0), jnp.zeros((b, res, res, 3)))
    )
    params = variables["params"]
    batch_stats = variables["batch_stats"]
    opt = (optax.sgd(0.1, momentum=0.9) if spec.get("opt") == "sgd"
           else optax.adamw(1e-4))
    opt_state = jax.eval_shape(opt.init, params)

    def loss_fn(params, batch_stats, images, labels):
        logits, updates = model.apply(
            {"params": params, "batch_stats": batch_stats}, images,
            mutable=["batch_stats"],
        )
        loss = optax.softmax_cross_entropy_with_integer_labels(
            logits, labels
        ).mean()
        return loss, updates["batch_stats"]

    def train_step(params, batch_stats, opt_state, step, images, labels):
        (loss, new_stats), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            params, batch_stats, images, labels
        )
        updates, opt_state = opt.update(grads, opt_state, params)
        # The committed module carries a `state_step` scalar: this is a flax
        # TrainState step counter, and bumping it is its extra add/constant.
        return (optax.apply_updates(params, updates), new_stats, opt_state,
                step + 1, loss)

    step = jax.ShapeDtypeStruct((), jnp.int32)
    args = (params, batch_stats, opt_state, step, images, labels)
    if num_devices == 1:
        lowered = jax.jit(train_step).lower(*args)
    else:
        mesh = Mesh(np.array(jax.devices()[:num_devices]), ("fsdp",))
        p_sh = _fsdp_common.fsdp_shardings(params, mesh, num_devices)
        b_sh = _fsdp_common.fsdp_shardings(batch_stats, mesh, num_devices)
        o_sh = _fsdp_common.fsdp_shardings(opt_state, mesh, num_devices)
        repl = NamedSharding(mesh, P())
        lowered = jax.jit(
            train_step,
            in_shardings=(p_sh, b_sh, o_sh, repl, repl, repl),
            out_shardings=(p_sh, b_sh, o_sh, repl, repl),
        ).lower(*args)

    lowered.compile()
    print(f"{model_name} train_step lowered on {num_devices} device(s) -> {out}")
    return _fsdp_common.report(out, num_devices)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2]), sys.argv[3]))
