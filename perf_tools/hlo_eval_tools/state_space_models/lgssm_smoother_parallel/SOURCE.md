# Source — `lgssm_smoother_parallel`

**dynamax**'s parallel RTS smoother — an associative-scan smoother over a
linear Gaussian state space model.

This directory names an *algorithm*, not a model. In `state_space_models/`,
"inference" means state estimation, which is why there is no `training/` leaf
here; the parameter-estimation counterpart is
[`../lgssm_sgd`](../lgssm_sgd/SOURCE.md).

| | |
| --- | --- |
| Upstream | [probml/dynamax](https://github.com/probml/dynamax), `dynamax.linear_gaussian_ssm` parallel inference |
| Lowered with | `jax`/`jaxlib` 0.12.1 (a source build — the rest of the corpus is 0.10.2) |
| Modules | `inference/{1,2,4,8}gpu` |

## Shapes

`LinearGaussianSSM` with state dim 16 and emission dim 8, over
`emissions f32[4096,8]` — 4096 timesteps, the same inputs as
[`../lgssm_filter_parallel`](../lgssm_filter_parallel/SOURCE.md). Inputs are
synthetic.

## Sharding

Over the **time** axis (4096 steps) — the axis the associative scan runs along,
and the only one large enough to split. The small model parameters stay
replicated.

## Note on FFI custom calls

This lowers through JAX's platform-agnostic path, so the Cholesky and
triangular solves stay as native HLO ops instead of becoming
`lapack_spotrf_ffi` / `hipsolver_potrf_ffi` custom calls, which neither convert
to StableHLO nor replay. The committed modules carry no custom call.

That matters because `multihost_hlo_runner` runs without JAX in the process and
cannot resolve FFI handlers that live in JAX's own plugin:

```
NOT_FOUND: No FFI handler registered for hipsolver_potrf_ffi on a platform ROCM
```

See [`../../README.md`](../../README.md) for the corpus-wide provenance note.
