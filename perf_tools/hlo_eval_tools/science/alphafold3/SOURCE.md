# Source — `alphafold3`

**AlphaFold 3**, DeepMind's protein structure prediction network.

| | |
| --- | --- |
| Upstream | [google-deepmind/alphafold3](https://github.com/google-deepmind/alphafold3) **v3.0.5** |
| Lowered with | `jax`/`jaxlib` 0.10.2 (the version AF3 v3.0.5 itself pins), `dm-haiku` 0.0.17, `optax` |
| Modules | `training/{1,2,4,8}gpu`, `inference/{1,2,4,8}gpu` |

Setup: `git clone --branch v3.0.5 https://github.com/google-deepmind/alphafold3`,
then `pip install ./alphafold3 && build_data` (`build_data` generates the CCD).

Weights are randomly initialised and the inputs are synthetic: the corpus is
compilation-only, so no checkpoint — and so none of AF3's model-parameter terms
— is involved.

## Feature shapes

150 tokens, 24 dense atoms, MSA depth 16384, 4 templates, 113 queries.

## `inference/`

`jax.jit` over the public network's `apply_fn` — this is the real released
model, the part AlphaFold 3 ships.

## `training/`

**AlphaFold 3 is released inference-only, so this is a surrogate.** The step is
`jax.grad` over the public network plus an `optax` Adam update: the backward
pass and the optimizer update are the real thing, and only the loss is a
stand-in — it sums the floating-point leaves of the network output rather than
computing a real objective. The model is therefore Haiku + optax by
construction; it is not OpenFold or Equinox.

What is differentiated follows AF3 *training* rather than `Model.__call__`: the
Evoformer trunk, then the diffusion head run **once** at a single noise level,
plus the distogram and confidence heads. `Model.__call__` instead runs
`diffusion_head.sample()`, a multi-step sampler — differentiating through that
would blow the graph up for no benefit, and it is not what training does.

Device counts are host devices: each parameter's first N-divisible axis is
sharded over an `fsdp` mesh axis, matching the multi-GPU inference modules.

## Why these were lowered on CPU

Both workloads were lowered on the **CPU** backend with
`--xla_force_host_platform_device_count=N`, because the released ROCm plugin
needs a ROCm 7 userspace the dumping host did not have. Pre-optimization HLO is
backend-independent apart from `entry_computation_layout`, and lowering on CPU
additionally forces AF3's `tokamax` attention and gated-linear-unit kernels onto
their XLA fallbacks — which is what the checked-in modules use. No module in
`science/` carries a non-Shardy custom call.

`tokamax` logs a "Not supported on cpu" traceback per kernel as it falls back;
that is expected, not a failure.

See [`../../README.md`](../../README.md) for the corpus-wide provenance note.
