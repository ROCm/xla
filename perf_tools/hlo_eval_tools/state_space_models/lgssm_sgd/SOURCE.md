# Source — `lgssm_sgd`

**dynamax**'s LGSSM parameter estimation — one optimizer step on the linear
Gaussian state space model's marginal log-likelihood.

This directory names an *algorithm*, not a model. In `state_space_models/`,
"training" means parameter estimation, and this is the one entry of that kind —
which is why it has no `inference/` leaf. Its state-estimation counterparts are
the four `*_parallel` algorithms beside it.

| | |
| --- | --- |
| Upstream | [probml/dynamax](https://github.com/probml/dynamax), `dynamax.linear_gaussian_ssm.LinearGaussianSSM` |
| Lowered with | `jax`/`jaxlib` 0.12.1 (a source build — the rest of the corpus is 0.10.2), `optax` 0.2.8 |
| Modules | `training/{1,2,4,8}gpu` |

## Shapes

State dim 16, emission dim 8, no inputs
(`dynamics_input_weights f32[16,0]`), over `batch_emissions f32[4,1024,8]` — 4
sequences of 1024 timesteps. Inputs are synthetic.

## The step

One `optax` optimizer step on the LGSSM marginal log-likelihood.

Multi-device sharding follows the other `state_space_models/` entries: over the
sequence axis, with the small model parameters replicated.

## Note on FFI custom calls

The committed module contains native `cholesky` and `triangular-solve` HLO ops
and no custom call. The FFI handler problem the README documents for this
category (`hipsolver_potrf_ffi`) bites at *replay* time, not at dump time: the
pre-optimization HLO still carries the portable ops.

See [`../../README.md`](../../README.md) for the corpus-wide provenance note.
