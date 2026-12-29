# Source — `colabfold`

**ColabFold**'s AlphaFold 2, in single-sequence mode.

| | |
| --- | --- |
| Upstream | `alphafold-colabfold` **2.3.29** with `colabfold_kernels` — the [ColabFold](https://github.com/sokrypton/ColabFold) packaging of AlphaFold 2 |
| Lowered with | `jax`/`jaxlib` 0.10.2, `dm-haiku`, `optax`, plus `dm-tree`, `ml-collections`, `scipy`, `immutabledict`, `chex`, `biopython`, `pandas` |
| Modules | `training/{1,2,4,8}gpu`, `inference/{1,2,4,8}gpu` |

Weights are randomly initialised and the inputs are synthetic: the corpus is
compilation-only, so no checkpoint and no MSA search is involved.

## Feature shapes

50 residues, MSA depth 1 (single-sequence), no templates.

## `inference/`

`jax.jit` over the public `apply_fn` — the real released AlphaFold 2 network.

The `1gpu` leaf is a separate dump from the multi-GPU ones (`module_0200`
against `module_0038`) and has 261 entry parameters where they have 267, so the
four leaves are not one partitioning of a single program.

## `training/`

**AlphaFold 2 has no public training pipeline, so this is a surrogate.** The
step is `jax.grad` over the same public `apply_fn` the inference modules come
from, plus an `optax` Adam update: the backward pass and the optimizer update
are the real thing, and only the loss is a stand-in — it sums the
floating-point leaves of the network output rather than computing a real
objective. The model is therefore Haiku + optax by construction; it is not
OpenFold or Equinox.

Device counts are host devices: each parameter's first N-divisible axis is
sharded over an `fsdp` mesh axis, matching the multi-GPU inference modules.

## Why these were lowered on CPU

Both workloads were lowered on the **CPU** backend with
`--xla_force_host_platform_device_count=N`, because the released ROCm plugin
needs a ROCm 7 userspace the dumping host did not have. Pre-optimization HLO is
backend-independent apart from `entry_computation_layout`. No module in
`science/` carries a non-Shardy custom call.

See [`../../README.md`](../../README.md) for the corpus-wide provenance note.
