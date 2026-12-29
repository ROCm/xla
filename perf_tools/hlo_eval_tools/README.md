# HLO Eval Tools

Per-module microbenchmarks for XLA on ROCm. This tool takes the **pre-optimization
HLO dumps** produced by a real JAX or TF model, runs each HLO module on the GPU
through `multihost_hlo_runner`, and records the measured per-module execution
time. Accumulating those times into a CSV over many runs gives a clear picture of
**how much each HLO submodule of a model costs on XLA**, and lets you track that
cost across ROCm versions / XLA revisions.

It covers **both training and inference workloads**. Training and inference emit
different HLO (the training step adds the backward pass, gradient/all-reduce, and
optimizer-update modules that inference never runs), so each model is split into a
`training/` and an `inference/` subdirectory of HLO dumps that are benchmarked
independently.

It is built on the upstream `multihost_hlo_runner` tool and its CSV profiling
output (the `--append_profile_to_csv_file` flag), from [openxla/xla#42696](https://github.com/openxla/xla/pull/42696)

## What this measures (and what it does *not*)

These are **clean, per-kernel microbenchmarks** run one HLO module at a time. Each
number answers:

> "How fast is *this one HLO module* on *this GPU / this ROCm version*?"

That makes them excellent for regression tracking, per-op/per-fusion cost
attribution, and ROCm-version comparisons.

They are **not** end-to-end model latency. Because modules are replayed in
isolation, the numbers deliberately exclude:

- Python / framework dispatch overhead,
- host<->device transfer and input-pipeline effects seen in a live model,
- cross-module scheduling, overlap, and memory-pressure interactions,
- the full sequence/quantity of modules an actual inference or training step runs.

So do **not** read these to answer "how long does my model take." Use them to
answer "how fast is this module, and did it regress?"

> Compare with the sibling [`rocm_latency_check_tool`](../rocm_latency_check_tool/README.md),
> which is a synthetic HIP-runtime latency benchmark. This tool instead replays
> **real HLO modules** from real models.

## Where the HLO dumps come from

Run your JAX / TF model with XLA HLO dumping enabled and collect the
**unoptimized** (`before_optimizations`) HLO modules. A common way to dump is:

```bash
XLA_FLAGS="--xla_dump_to=/tmp/hlo_dump --xla_dump_hlo_as_text" python my_model.py
```

For JAX you can also use `jax.jit(...).lower(...).compiler_ir("hlo")` /
`.as_text()` to write the module out. The tool consumes the **pre-optimization**
HLO so that the timing reflects the full XLA compile + execute path (XLA still
optimizes the module internally before running it), not a pre-optimized artifact.

Dump the model **twice** — once in a training configuration (forward + backward +
optimizer step) and once in an inference/serving configuration (forward only) —
and store the resulting modules under the model's `training/` and `inference/`
subdirectories respectively.

> **Training HLO is dumped from a single node.** This is intentional
> and does not limit the tool's validity: the number of *nodes* does not change
> the per-submodule compute kernels, so the performance numbers this tool
> verifies hold regardless of how many nodes a real training run uses. For a
> given device count and sharding, the logical HLO is essentially the same across
> node counts — the only real difference is how the collectives are implemented
> and mapped onto the network fabric, not the compute modules being benchmarked
> here.

## Directory layout

Models are grouped into category folders; each model has a `training/` directory
and an `inference/` directory that is further split by device count
(`1gpu/`, `2gpu/`, `4gpu/`, `8gpu/`); the FP8 variants have a `training/`
directory only:

```
hlo_eval_tools/
  <category>/
    <model>/
      training/               # training step (fwd + bwd + optimizer)
      inference/
        1gpu/                 # single-device inference (no sharding)
        2gpu/  4gpu/  8gpu/   # multi-GPU inference (see "Multi-GPU inference")
```

`training/` is split by device count exactly like `inference/`: every model is
dumped at 1, 2, 4 and 8 GPUs under `training/<N>gpu/`. The four
`state_space_models/` algorithms with no training workload are the only
exception, and they have no `training/` leaf at all.

The intended set of model directories is:

```
hlo_eval_tools/
  large_language_models/
    deepseek2_16b/{training,inference}/
    gemma3_4b/{training,inference}/
    gp3_oss_20b/{training,inference}/
    llama3_8b/{training,inference}/
    llama3_8b_fp8/training/
    mixtral_8x7b/{training,inference}/
    mixtral_8x7b_fp8/training/
    qwen3_14b/{training,inference}/
    qwen3_14b_fp8/training/
    gpt_j_6b/{training,inference}/
    flan_t5_large/{training,inference}/
  vision_diffusion/
    resnet50/{training,inference}/
    imagenette/{training,inference}/
    efficientnet/{training,inference}/
    vit/{training,inference}/
    mlp_mixer/{training,inference}/
    clip/{training,inference}/
    detr/{training,inference}/
    stable_diffusion_1_5/{training,inference}/
    sdxl/{training,inference}/
    dit/{training,inference}/
  multimodal/
    paligemma/{training,inference}/
    siglip/{training,inference}/
    lit/{training,inference}/
    cappa/{training,inference}/
  science/
    alphafold3/{training,inference}/   # both split 1/2/4/8gpu
    colabfold/{training,inference}/    # both split 1/2/4/8gpu
  state_space_models/
    hmm_filter_parallel/inference/
    hmm_smoother_parallel/inference/
    lgssm_filter_parallel/inference/
    lgssm_sgd/{training}/
    lgssm_smoother_parallel/inference/
  physics_simulation/
    humanoid/{training,inference}/     # both split 1/2/4/8gpu
    shadow_hand/{training,inference}/  # both split 1/2/4/8gpu
    barkour/{training,inference}/      # both split 1/2/4/8gpu
```

Each leaf directory holds the `*.hlo` (or `*.txt` / proto) modules dumped from
that model in that workload. Grouping by model + workload keeps the per-module
CSV headers scoped to a single run and makes cross-run comparison straightforward.

| Category folder | Models |
| --- | --- |
| `large_language_models/` | `deepseek2_16b`, `gemma3_4b`, `gp3_oss_20b`, `llama3_8b`, `mixtral_8x7b`, `qwen3_14b`, `gpt_j_6b`, `flan_t5_large`; FP8 training: `llama3_8b_fp8`, `mixtral_8x7b_fp8`, `qwen3_14b_fp8` |
| `vision_diffusion/` | `resnet50`, `imagenette`, `efficientnet`, `vit`, `mlp_mixer`, `clip`, `detr`, `stable_diffusion_1_5`, `sdxl`, `dit` |
| `multimodal/` | `paligemma`, `siglip`, `lit`, `cappa` |
| `science/` | `alphafold3`, `colabfold` |
| `state_space_models/` | `hmm_filter_parallel`, `hmm_smoother_parallel`, `lgssm_filter_parallel`, `lgssm_smoother_parallel`, `lgssm_sgd` |
| `physics_simulation/` | `humanoid`, `shadow_hand`, `barkour` |

`state_space_models/` is a different kind of category from the others - each
directory names a [dynamax](https://github.com/probml/dynamax) *algorithm*, not
a model. In this context 'inference' is state estimation and 'training' is parameter estimation.
Note that for some of these models JAX normally lowers `cholesky`, `lu`, `lu_pivots_to_permutation` and `lgamma` ops
to FFI custom calls whose handlers live in JAX's own plugin. `multihost_hlo_runner` running without JAX in the
process cannot resolve those handlers and fails outright:

```
NOT_FOUND: No FFI handler registered for hipsolver_potrf_ffi on a platform ROCM
```
A workaround is to, instead of JAX custom calls, use XLA native ops. Do note that this means we are effectively not testing the original workload, and that execution time is in most cases worse when using native ops. The problematic models and slowdowns are shown in table below:

| Module | Slowdown (native-op vs. FFI) |
  | --- | ---: |
  | `lgssm_sgd` | 1.49x |
  | `lgssm_filter_parallel` | 2.30x |
  | `lgssm_smoother_parallel` | 3.21x |

> **These slowdowns predate the current modules.** They were measured against
> the original native-op substitution, which expanded LU by hand. All three
> models were later re-dumped at 1/2/4/8 GPUs, substituting Cholesky for
> `jnp.linalg.slogdet` / `jnp.linalg.solve` instead. That is still native ops
> and still custom-call free, but it is a much cheaper substitution: the
> current `lgssm_filter_parallel` module is 4751 ops against the original's
> 16929, and `lgssm_smoother_parallel` 5275 against 17453. Re-measure before
> quoting these ratios.

`physics_simulation/` holds modules from
[MuJoCo MJX](https://github.com/google-deepmind/mujoco/tree/main/mjx). Similarly to 
`state_space_models/` the category needs its `training/` and `inference/`
split read differently from the rest of the corpus. Here,
`inference/` is forward simulation, i.e. what a deployed controller runs, and what
the rollout phase of a PPO training run runs, and `training/` is one analytic
policy gradient (APG) step, the only configuration in which the physics itself
is differentiated. Both PPO and APG are training algorithms; the split here is by
what the physics engine is asked to do, not by whether learning is happening.

The Vision-language / multimodal models (plus `vit` and `mlp_mixer`) are drawn
from Google Research's [`big_vision`](https://github.com/google-research/big_vision)
codebase, which covers a range of complementary op mixes: `vit` (pure attention +
GEMM), `mlp_mixer` (all-MLP, no attention/conv), `siglip` / `lit` (contrastive
dual-encoder image-text), `cappa` (image-captioning encoder-decoder), and
`paligemma` (a full vision-language generative model).

## Collection status

The table below reflects the HLO currently checked in under each model directory
(models are grouped on disk under the category folders listed above). All files
are pre-optimization (`before_optimizations`) HLO text modules. A *training*
module is the fused training step (forward + backward + optimizer); *inference*
modules are the forward/serving step.

The **Training** and **Inference** columns give the **GPU counts** each workload
was dumped at (not module counts). Both workloads are dumped separately at each
listed count, under `training/<N>gpu/` and `inference/<N>gpu/`.

Provenance: dumped with a from-source build of ROCm JAX/XLA (`jax 0.10.2` built
against the `rocm-jaxlib-v0.10.2` XLA branch) on a gfx950 node; the three FP8
variants were dumped later, with the released `jax` 0.10.2 wheels (see
[FP8 training modules](#fp8-training-modules)). Scope is
compilation-only — synthetic inputs and randomly-initialized weights are enough to
emit the `before_optimizations` HLO, so no trained checkpoints or datasets are
needed. All training is dumped at 1, 2, 4 and 8 GPUs with FSDP sharding.

The 1-GPU LLM training modules were added later than the 8-GPU ones, from the
same MaxText `87331f618a`, lowered on the CPU backend with
`--xla_force_host_platform_device_count=1` (plus
`skip_jax_distributed_system=true`, since MaxText's `hardware=cpu` path
otherwise expects XPK's `JOB_INDEX` / `PROCESSES_IN_JOB`). Each one was checked
against its 8-GPU sibling and has an **identical opcode histogram** — at
`before_optimizations` the collectives have not been inserted yet, so the pair
differs only in the Shardy mesh (`"fsdp"=8` vs `"fsdp"=1`) and the per-operand
shardings (`devices=[...]` giving way to `{replicated}`). The MoE models need
`sparse_matmul=false`: MaxText's default MoE path is a Pallas megablox kernel
that lowers only in interpret mode on CPU, and the committed 8-GPU modules do
not use it either — they carry no Pallas custom call and no `ragged-dot`, only
plain `dot`. This holds for every 1-GPU training leaf except the three re-dumped
at a smaller memory footprint, which deliberately no longer match their
multi-GPU siblings; see
[Reduced-memory 1-GPU training modules](#reduced-memory-1-gpu-training-modules).
The MaxText training modules of `llama3_8b`, `qwen3_14b` and `mixtral_8x7b` are
reproduced byte for byte by MaxText `87331f618a`, at each leaf's own flags (see
[FP8 training modules](#fp8-training-modules)). Multi-GPU inference uses
tensor-parallel for the MaxText LLMs and FSDP for everything else (see
[Multi-GPU inference](#multi-gpu-inference)).

#### Reduced-memory 1-GPU training modules

The MaxText defaults the corpus is dumped at — batch 12, seq 2048, and
`weight_dtype`/`grad_dtype: float32` (`dtype: bfloat16` is compute only) — put
~16 bytes/param of resident state on the device. That floor, not activations, is
what kept the larger LLM training modules off a device smaller than SPX, such as
a ~144 GiB DPX partition. Three `training/1gpu` leaves are therefore dumped at
reduced settings instead of the corpus defaults:

| Leaf | Differs from the corpus defaults | Module |
| --- | --- | :---: |
| `llama3_8b` | `per_device_batch_size=4` | `module_0034` |
| `qwen3_14b` | `per_device_batch_size=4`, `weight_dtype`/`grad_dtype=bfloat16` | `module_0034` |
| `deepseek2_16b` | `per_device_batch_size=1`, `weight_dtype`/`grad_dtype=bfloat16` | `module_0038` |

Only `training/1gpu` is affected; the 2/4/8-GPU leaves of all three are
unchanged, so within each of these models the 1-GPU module is not comparable
with its siblings, and its own history has a step change where it was replaced.

Measured on MI355X gfx950 (SPX, 287.98 GiB), XLA `033c5976d6`, hermetic ROCm
10.2.0, against a 129.6 GiB pool — a DPX device (~143.99 GiB) at
`--gpu_client_mem_fraction=0.9`, emulated on SPX by halving the fraction:
578.8 ms for `llama3_8b`, 1061.5 ms for `qwen3_14b`, 337.3 ms for
`deepseek2_16b`. These are SPX timings at a DPX-sized *memory budget*; DPX also
halves the XCDs, so they say only that the module fits, not what it would cost
there.

**On a device smaller than SPX these still need `--gpu_client_mem_fraction=0.9`,
and the scripts cannot pass it.** `run_hlo_eval.sh` has no hook for extra runner
flags, and `XLA_CLIENT_MEM_FRACTION` is a Python-layer variable
`hlo_runner_main` does not read. At the 0.75 default a DPX device gives a 108
GiB pool, which none of the three fit. Until a flag hook exists, run them
directly:

```sh
HIP_VISIBLE_DEVICES=0 XLA_FLAGS='--xla_gpu_enable_command_buffer= ' \
  hlo_runner_main --device_type=gpu --hlo_argument_mode=uninitialized \
    --num_repeats=5 --profile_execution=true --gpu_client_mem_fraction=0.9 \
    large_language_models/qwen3_14b/training/1gpu/*.txt
```

Which lever works depends on where a model's resident state sits relative to the
pool. `llama3_8b` was at ~90 GiB resident, well under it, so activations were
the binding term and batch alone fixed it. `qwen3_14b` was at ~123 GiB: batch
did nothing (136.6 GiB at batch 12 *and* at batch 4, identical) and only cutting
the dtype floor helped. `deepseek2_16b` needed both — bf16 dropped resident
124 → 87.8 GiB, which moved it into the regime where batch helps, but bf16 alone
still missed by 2.4 GiB.

Three models have no setting that fits them this way. `mixtral_8x7b` and
`mixtral_8x7b_fp8` still want 143.0 GiB at bf16 and batch 1, essentially the
whole DPX device. `gp3_oss_20b` reached 139.6 GiB at fp32 and batch 1.
`gpt_j_6b` is already at batch 4×128 with a maximum allocation of 803 MiB —
pure state, and not a MaxText dump.

**Peak demand is not monotonic in these knobs.** XLA re-schedules to whatever
pool it is handed, so lowering the resident floor can raise total demand:
`gp3_oss_20b` needed 139.6 GiB at fp32/bs1 but 162.2 GiB at bf16/bs1 — resident
fell 11 GiB while the activation request rose from 11.87 to 45.31 GiB. Likewise
`qwen3_14b` demanded 136.6 GiB from a 129.6 GiB pool but 110.0 GiB from a 108
GiB one. Measure each combination; do not extrapolate.

`alphafold3` and `colabfold` training is the one part of the corpus not dumped
from a published training pipeline — AlphaFold 3 is released inference-only and
AlphaFold 2, which ColabFold wraps, has none either. Their training step is
`jax.grad` over the same public `apply_fn` the inference modules come from,
plus an optax Adam update, so the backward pass and the optimizer update are
real and only the loss is a surrogate — it sums the floating-point leaves of
the network output rather than computing a real objective. Both are therefore
Haiku + optax by construction; neither is an OpenFold or Equinox model.

`alphafold3` differentiates what AF3 training trains, not `Model.__call__`: the
Evoformer trunk, the diffusion head run **once** at a single noise level, and
the distogram and confidence heads. `Model.__call__` runs
`diffusion_head.sample()`, a multi-step sampler, and differentiating through it
would blow up the graph for nothing. Feature shapes are lifted from the
checked-in inference modules so each training step describes the same network:
`alphafold3` 150 tokens, 24 dense atoms, MSA depth 16384, 4 templates (from
`inference/8gpu/module_0052`); `colabfold` 50 residues, MSA depth 1, no
templates (from `inference/1gpu/module_0200`). Device counts are host devices,
not GPUs: each parameter's first N-divisible axis is sharded over an `fsdp`
mesh axis, matching the sharding style of the multi-GPU inference modules.

`alphafold3` was dumped against `dm-haiku==0.0.17` with `alphafold3` v3.0.5,
`colabfold` against `alphafold-colabfold==2.3.29` with `colabfold_kernels`.
Both were lowered with `jax` 0.10.2 — the corpus version, and the version
AlphaFold3 v3.0.5 itself pins — on the **CPU** backend with
`--xla_force_host_platform_device_count=N`, because the released ROCm plugin
needs a ROCm 7 userspace that the dumping host did not have. Pre-optimization
HLO is backend-independent apart from `entry_computation_layout`, and lowering
on CPU additionally forces AlphaFold3's `tokamax` attention and gated-linear-unit
kernels onto their XLA fallbacks, which is what the checked-in inference modules
use: no module in `science/` carries a non-Shardy custom call.

| Model | Training (GPUs) | Inference (GPUs) | Source / notes |
| --- | :---: | :---: | --- |
| `llama3_8b` | 1‡ / 2 / 4 / 8 | 1 / 2 / 4 / 8 | MaxText; tensor-parallel; prefill + generate |
| `deepseek2_16b` | 1‡ / 2 / 4 / 8 | 1 / 2 / 4 / 8 | MaxText MLA; decode needs `mla_naive_kvcache=False` |
| `gemma3_4b` | 1 / 2 / 4 / 8 | 1 / 2 / 4 / 8† | MaxText. **† the 8-GPU inference modules are a modified gemma3-4b** (`base_num_kv_heads=8`, i.e. MHA) — stock gemma3-4b has 4 KV heads, which 8-way tensor-parallel cannot shard. Not comparable with its own 1/2/4-GPU modules. |
| `gp3_oss_20b` | 1 / 2 / 4 / 8 | 1 / 2 / 4 / 8 | MaxText (gpt-oss-20b); 1-GPU training too large to replay on one GPU |
| `mixtral_8x7b` | 1 / 2 / 4 / 8 | 1 / 2 / 4 / 8 | MaxText; 1-GPU inference leaf has 2 prefill buckets + generate; 1-GPU training too large to replay on one GPU |
| `qwen3_14b` | 1‡ / 2 / 4 / 8 | 1 / 2 / 4 / 8 | MaxText |
| `llama3_8b_fp8` | 1 / 2 / 4 / 8 | — | MaxText `quantization=fp8`; see [FP8 training modules](#fp8-training-modules) |
| `mixtral_8x7b_fp8` | 1 / 2 / 4 / 8 | — | MaxText `quantization=fp8`; 1-GPU too large to replay on one GPU |
| `qwen3_14b_fp8` | 1 / 2 / 4 / 8 | — | MaxText `quantization=fp8` |
| `gpt_j_6b` | 1 / 2 / 4 / 8 | 1 / 2 / 4 / 8 | HF `FlaxGPTJForCausalLM`; multi-GPU = FSDP |
| `flan_t5_large` | 1 / 2 / 4 / 8 | 1 / 2 / 4 / 8 | HF `FlaxT5ForConditionalGeneration`; multi-GPU = FSDP |
| `resnet50` | 1 / 2 / 4 / 8 | 1 / 2 / 4 / 8 | big_vision BiT ResNetV2-50 |
| `imagenette` | 1 / 2 / 4 / 8 | 1 / 2 / 4 / 8 | flax ResNet-18 (10-class); added beyond the canonical set |
| `efficientnet` | 1 / 2 / 4 / 8 | 1 / 2 / 4 / 8 | EfficientNet-B0 (flax implementation) |
| `vit` | 1 / 2 / 4 / 8 | 1 / 2 / 4 / 8 | big_vision ViT-B/16 |
| `mlp_mixer` | 1 / 2 / 4 / 8 | 1 / 2 / 4 / 8 | big_vision Mixer-B/16 |
| `clip` | 1 / 2 / 4 / 8 | 1 / 2 / 4 / 8 | big_vision `two_towers` (softmax contrastive) |
| `detr` | 1 / 2 / 4 / 8 | 1 / 2 / 4 / 8 | DETR (flax impl); Hungarian matching runs host-side |
| `stable_diffusion_1_5` | 1 / 2 / 4 / 8 | 1 / 2 / 4 / 8 | diffusers Flax SD v1.x UNet + pipeline |
| `sdxl` | 1 / 2 / 4 / 8 | 1 / 2 / 4 / 8 | diffusers Flax SDXL UNet |
| `dit` | 1 / 2 / 4 / 8 | 1 / 2 / 4 / 8 | DiT-B/2 (flax implementation) |
| `paligemma` | 1 / 2 / 4 / 8 | 1 / 2 / 4 / 8 | big_vision PaliGemma (ViT + Gemma-2B) |
| `siglip` | 1 / 2 / 4 / 8 | 1 / 2 / 4 / 8 | big_vision `two_towers` (sigmoid loss) |
| `lit` | 1 / 2 / 4 / 8 | 1 / 2 / 4 / 8 | big_vision `two_towers` (image tower locked) |
| `cappa` | 1 / 2 / 4 / 8 | 1 / 2 / 4 / 8 | big_vision CapPa (ViT encoder + AR decoder) |
| `alphafold3` | 1 / 2 / 4 / 8 | 1 / 2 / 4 / 8 | training is a surrogate-loss step (no public training path); 150 tokens, 16384 MSA rows, 4 templates |
| `colabfold` | 1 / 2 / 4 / 8 | 1 / 2 / 4 / 8 | AlphaFold2 single-sequence; training is a surrogate-loss step (no public training path); 50 residues |
| `hmm_filter_parallel` | — | 1 / 2 / 4 / 8 | dynamax; associative-scan HMM forward filter |
| `hmm_smoother_parallel` | — | 1 / 2 / 4 / 8 | dynamax; associative-scan HMM smoother |
| `lgssm_filter_parallel` | — | 1 / 2 / 4 / 8 | dynamax; associative-scan Kalman filter |
| `lgssm_smoother_parallel` | — | 1 / 2 / 4 / 8 | dynamax; associative-scan RTS smoother |
| `lgssm_sgd` | 1 / 2 / 4 / 8 | — | dynamax; one SGD step on the LGSSM marginal log-likelihood |
| `humanoid` | 1 / 2 / 4 / 8 | 1 / 2 / 4 / 8 | MJX `humanoid`; inference is forward simulation, training is one APG step |
| `shadow_hand` | 1 / 2 / 4 / 8 | 1 / 2 / 4 / 8 | MJX `shadow_hand`; inference is forward simulation, training is one APG step |
| `barkour` | 1 / 2 / 4 / 8 | 1 / 2 / 4 / 8 | MJX `barkour`; inference is forward simulation, training is one APG step |

`‡` marks a `training/1gpu` leaf dumped at reduced batch and/or `bfloat16`
weights and gradients rather than the corpus defaults, so that it fits a device
smaller than SPX; see
[Reduced-memory 1-GPU training modules](#reduced-memory-1-gpu-training-modules).

`—` in Inference means the FP8 variants are training-only. For the 5
`state_space_models/` rows, `—` instead means this
dynamax *algorithm* has no corresponding workload at all - each directory there
is a single algorithm, not a model with both a training and an inference form.
In total the tree holds 273 HLO modules across 32 models and the FP8 variants of three of
them: 124 training + 149 inference (each summed over its per-device-count leaves).
Each LLM inference leaf holds its `prefill` + `generate` modules
(mixtral's 1-GPU leaf: 2 prefill buckets + generate); every other inference leaf
holds one forward module.

Known gaps and caveats:

- `alphafold3` / `colabfold` have no public training path, so their training
  modules use a surrogate loss (see above).
- `imagenette`, `dit`, `efficientnet` and `detr` have no canonical JAX/Flax
  reference in the source stack. Their original implementations were never
  checked in, so each was reconstructed from its committed module's parameter
  shapes: ResNet-18, DiT-B/2, EfficientNet-B0, and
  a 5-conv backbone + 6+6 transformer with 100 queries. All four match the
  committed module on parameter count; `imagenette` and `dit` also match its
  opcode histogram exactly, `efficientnet` to 0.2% and `detr` to 0.5%.
- `gp3_oss_20b` and `mixtral_8x7b` (and its FP8 variant) have 1-GPU training
  modules that are too large to replay on a single GPU. They are dumped for
  completeness.
- The 2/4/8-GPU training modules were added after the 1-GPU ones and are
  lowered on the CPU backend; they are structurally exact but not byte-identical
  to a GPU lowering. `lgssm_sgd` is lowered through JAX's platform-agnostic path
  so its Cholesky and triangular solves stay native HLO ops: the CPU and ROCm
  paths emit `lapack_spotrf_ffi` / `hipsolver_potrf_ffi` custom calls, which
  neither convert to StableHLO nor replay.
- `flan_t5_large`, `lgssm_sgd` and the two `lgssm_*_parallel` algorithms have
  their 1-GPU module regenerated the same way as their 2/4/8 siblings,
  so all four device counts of each are directly comparable. For the two
  `lgssm_*_parallel` ones this replaced a markedly heavier module -- see the
  note under the native-op table above.
- **`gemma3_4b`'s 8-GPU inference modules describe a different network from its
  1/2/4-GPU ones.** Stock gemma3-4b is GQA with 8 query heads over
  `base_num_kv_heads: 4`, and inference for the MaxText LLMs is tensor-parallel,
  so 8 devices cannot shard 4 KV heads. The 8-GPU modules were therefore dumped
  with `override_model_config=True base_num_kv_heads=8`, making the model full
  MHA: the KV projections go from `f32[2560,5,4,256]` to `f32[2560,5,8,256]`
  and the cache from `bf16[5,1984,4,1,256]` to `bf16[5,1984,8,1,256]`, roughly
  doubling the KV parameters and cache traffic. Op counts drop slightly
  (prefill 3841 vs 3854, generate 4786 vs 4819) because MHA needs none of GQA's
  head-broadcast ops. **Do not read this model's inference timings as a 1->8
  scaling series**; the 8-GPU point is a different architecture.
- The three FP8 variants are **training-only by choice, not because fp8
  inference is impossible**. `maxtext.inference.decode` — the entry point every
  committed BF16 inference module came from — refuses it outright:

  ```python
  assert config.quantization != "fp8",       "fp8 on NVIDIA GPUs is not supported in decode.py yet"
  assert config.quantization != "nanoo_fp8", "NANOO fp8 on AMD MI300/MI325 GPUs is not supported in decode.py yet"
  ```

  That guard is `decode.py`'s alone: of MaxText's five inference entry points
  only it has the assert. Running `maxtext.inference.decode_multi` (same
  `maxengine.MaxEngine`, no guard) with `quantization=fp8` produces genuinely
  quantized modules — 7 distinct `Fp8DirectDotGeneralOp`s and 14 `f8e4m3fn`
  values in prefill, against 7 and 28 in the fp8 training module and zero of
  either in the BF16 inference module. The absent `f8e5m2` is correct: that is
  the gradient dtype, and inference has no backward pass.

  What stops it being checked in is shape, not capability: `decode_multi`
  hardcodes `_NUM_STREAMS = 5` and asserts streams <= batch, forcing
  `per_device_batch_size=5` where every other inference module is batch 1, so
  the fp8 modules would not be diffable against their BF16 siblings. Getting
  batch-1 fp8 inference means patching out `decode.py`'s one-line assert.
  Revisit if a later MaxText lifts it.

  Note when measuring: at `before_optimizations` an fp8 module has **no dots
  with fp8 operands** — Flax emits quantize/dequantize converts around a
  bf16 dot, and XLA fuses them into an fp8 dot later. The "dots with FP8
  operands" counts in [FP8 training modules](#fp8-training-modules) are
  post-optimization figures; counting them in the checked-in HLO gives zero
  for every model, fp8 or not.
- `lgssm_sgd` is the parameter-estimation entry whose inference counterparts
  are the four `*_parallel` algorithms, so it has no inference leaf.
- Multi-GPU sharding for the `state_space_models/` algorithms is over the
  **time** axis (4096 steps), the only axis large enough to split; their small
  model parameters stay replicated.
- **`barkour`'s four `training` leaves are checked in but `SKIP`ped**, because
  they fault on GPU with `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`.

## FP8 training modules

`llama3_8b_fp8`, `qwen3_14b_fp8` and `mixtral_8x7b_fp8` hold the training step of
the MaxText model of the same name with `quantization=fp8` (Flax's delayed
scaling), dumped in the configuration of the BF16 module beside it: 8 GPUs with
FSDP, global batch 96 x 2048 tokens. Only the quantization differs:

- Each quantized matmul quantizes its input and kernel to `f8e4m3fn` and the
  gradient of its output to `f8e5m2`, and keeps a scale and an amax history of
  1024 steps for each of the three. They are train state: per matmul, six more
  arrays enter the module and leave it updated.
- Llama 3.1 8B and Qwen3 14B quantize 7 matmuls per layer (query, key, value,
  attention output and the three MLP matmuls), Mixtral 8 (its router as well), so
  their modules take 42, 42 and 48 more arguments than the BF16 ones.
- The modules have as many dots as the BF16 ones (49, 57 and 57). 27, 27 and 32
  of them take FP8 operands; the others, the attention products and the logits
  matmul among them, are the same as in the BF16 module.

Replaying them exercises the XLA side of FP8 training: how the dots with FP8
operands are compiled, the layouts of the FP8 operands, and the fusions of the
quantization and of the amax reductions. On MI350X (gfx950) a dot with FP8
operands compiles to a Triton GEMM fusion whose dot has FP8 operands or to a
hipBLASLt FP8 GEMM (`__cublas$lt$matmul$f8`). Counted on two builds, as Triton
GEMM fusions + hipBLASLt FP8 GEMMs:

| Module | Dots with FP8 operands | `jax` 0.10.2 wheels (the dump run) | openxla/xla `daa2e70b` (`run_hlo_eval.sh`) |
| --- | ---: | ---: | ---: |
| `llama3_8b_fp8` | 27 | 13 + 14 | 21 + 6 |
| `qwen3_14b_fp8` | 27 | 4 + 23 | 18 + 9 |
| `mixtral_8x7b_fp8` | 32 | 10 + 22 | 16 + 16 |

The split between the two kinds differs between the builds; the sum is the same.
The runner built at `rocm-jaxlib-v0.10.2` (ROCm/xla `7b5ecf1c`), which measured
the checked-in times, was not counted.
Where neither applies, the GEMM rewriter converts the FP8 operands to BF16 (to
F16 when the dot's output is not BF16) without a warning, and the dot runs as a
GEMM of that type. So when one of these modules gets slower, dump its optimized
HLO (`XLA_FLAGS="--xla_dump_to=<dir> --xla_dump_hlo_as_text"`) and count the two
kinds of FP8 GEMM: together they should equal the dots with FP8 operands. The
count needs a GPU with the OCP FP8 types the modules use (`f8e4m3fn`, `f8e5m2`),
which XLA's ROCm backend supports on gfx950, gfx1200, gfx1201 and gfx1250.
MI300X (gfx942) has the FNUZ types only: there these dots are computed in 16
bits, and the count does not apply.

The FP8 modules were dumped from MaxText
[`87331f618a`](https://github.com/AI-Hypercomputer/maxtext/commit/87331f618a942660356a4958a64b27a88fdf0e80)
(2026-06-26; the Linen model is its default), the revision that reproduces the
three checked-in BF16 training modules byte for byte. A module records the paths
and line numbers of the Python sources it was traced from, so reproducing one
takes the same packages at the same paths:

- `ghcr.io/rocm/jax-ubu22.rocm7.2.4` and its system Python 3.12, with 8 GPUs
  visible (the FSDP axis and the global batch follow the device count);
- MaxText checked out at `/tf/jax-lab/targets/maxtext_release/maxtext`;
- the packages of MaxText's
  `src/dependencies/requirements/base_requirements/requirements.txt`, its `jax`
  and `jaxlib` lines replaced by `jax`, `jaxlib`, `jax-rocm7-plugin` and
  `jax-rocm7-pjrt` `==0.10.2`, resolved as of 2026-07-09 (`pip3 install uv`, then
  `uv pip install --system --python /usr/bin/python3.12 --exclude-newer
  2026-07-09T00:00:00Z -r <that list>`). That gives `flax` 0.12.7, `optax` 0.2.8
  and `absl-py` 2.5.0, the packages besides MaxText whose sources the modules
  record.

```bash
cd /tf/jax-lab/targets/maxtext_release/maxtext
PYTHONPATH=src JAX_ENABLE_COMPILATION_CACHE=false \
XLA_FLAGS="--xla_dump_to=<dump_dir> --xla_dump_hlo_as_text" \
python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml \
  run_name=dump base_output_directory=<out_dir> hardware=gpu dataset_type=synthetic \
  enable_checkpointing=false jax_cache_dir="" steps=1 attention=dot_product \
  model_name=llama3.1-8b quantization=fp8
```

Without `quantization=fp8` the command gives the BF16 module. `qwen3_14b_fp8` uses
`model_name=qwen3-14b`, `mixtral_8x7b_fp8` `model_name=mixtral-8x7b
sparse_matmul=false`. `JAX_ENABLE_COMPILATION_CACHE=false` and `jax_cache_dir=""`
keep a cached executable from skipping the compile, and with it the dump. The run
writes two `jit_train_step.before_optimizations.txt` modules, which differ in one
source location; the leaf holds the first. Both are written when the step is
compiled, so the dump is complete even if the run fails afterwards (ours stopped
at RCCL initialization, in its first step).

## Multi-GPU inference

Inference is dumped at 1, 2, 4 and 8 GPUs, one subdirectory per device count:
`<model>/inference/{1gpu,2gpu,4gpu,8gpu}/`. The `1gpu` modules are single-device
(no sharding). The `2gpu`/`4gpu`/`8gpu` modules are SPMD programs
(`num_partitions=N`) carrying the mesh + **Shardy** sharding annotations
(`xla.sdy.*`). Because the `before_optimizations` HLO is captured *before* the
partitioner runs, the cross-device collectives (all-gather / reduce-scatter) are
inserted by XLA at replay time inside `multihost_hlo_runner` — which is why
replaying them requires `--num_partitions=N --use_spmd_partitioning
--use_shardy_partitioner` (see [Usage](#usage)); the checked-in module holds the
shardings and `num_partitions=N` that drive that partitioning.

`alphafold3` and `colabfold` training is dumped the same way, under
`<model>/training/{1gpu,2gpu,4gpu,8gpu}/`, and replays under the same flags.

Sharding strategy by model family:

- Large language models (MaxText: `llama3_8b`, `gemma3_4b`, `gp3_oss_20b`,
  `mixtral_8x7b`, `qwen3_14b`): tensor-parallel decode
  (`ici_tensor_parallelism=N`); each device count keeps the prefill + generate
  modules.
- All other models (vision / diffusion / multimodal, plus `gpt_j_6b` and
  `flan_t5_large`): FSDP - every parameter is sharded along its largest
  N-divisible axis across an `("fsdp",)` mesh; params/state with no N-divisible
  axis are replicated.
- `alphafold3` / `colabfold`: the haiku forward is FSDP-sharded and AOT-compiled
  under a mesh (no weights or execution needed) to emit the `num_partitions=N`
  module.

Multi-GPU coverage is complete (1/2/4/8 for every model) except:

- `gemma3_4b`: no `8gpu` (it has only 4 KV heads, which cannot be tensor-sharded
  across 8 devices; 1/2/4 are present).

`deepseek2_16b` uses MLA and requires `mla_naive_kvcache=False` at decode time
(the default naive cache mis-sizes the 192-wide MLA key against a 128-wide
buffer); with that flag it dumps cleanly at 1/2/4/8 GPUs.

## Building `multihost_hlo_runner`

The tool ships with XLA and is built with Bazel from an XLA checkout. For ROCm:

```bash
bazel build -c opt --config=rocm \
  //xla/tools/multihost_hlo_runner:hlo_runner_main
```

The resulting binary is `bazel-bin/xla/tools/multihost_hlo_runner/hlo_runner_main`
(referred to below simply as `multihost_hlo_runner`).

## Usage

Profile every HLO module in one model directory and append the averaged timings
to a CSV. Note that the CSV path is given **without** the `.csv` extension — it is
added automatically:

```bash
./multihost_hlo_runner \
  --device_type=gpu \
  --num_partitions=8 --use_spmd_partitioning --use_shardy_partitioner \
  --hlo_argument_mode=uninitialized \
  --profile_execution=true \
  --append_profile_to_csv_file=results/llama3_8b_inference_8gpu \
  hlo_eval_tools/large_language_models/llama3_8b/inference/8gpu/*.txt
```

(The collected modules are `*.before_optimizations.txt`; adjust the glob to
`*.hlo` if you add modules in that format.)

**Multi-GPU modules need explicit flags.** The runner takes the device/partition
count from `--num_partitions` (default 1), **not** from the module. So for any
module with `num_partitions=N > 1` — the `inference/<N>gpu/` leaves and the
8-GPU MaxText LLM `training/` modules — you must pass `--num_partitions=N
--use_spmd_partitioning --use_shardy_partitioner` (and have N GPUs visible). The
runner partitions a module only with `--use_spmd_partitioning`;
`--use_shardy_partitioner` makes it partition with **Shardy**, which these modules
need because JAX lowered them with Shardy: they contain `xla.sdy.*` custom calls,
on which the GSPMD path (`--use_spmd_partitioning` alone) `RET_CHECK`s.
`--use_shardy_partitioner` alone partitions nothing: the GPU client then compiles
the whole module for every device, so each device holds the full arrays and runs
the full computation, without collectives. Omit the partition flags for the
single-device (`1gpu`, and the 1-GPU `training/`) modules.

`--hlo_argument_mode=uninitialized` is recommended for every run: it feeds
uninitialized argument buffers instead of generating random inputs, which greatly
reduces startup time for the large LLM / diffusion modules.

- `--profile_execution=true` enables execution profiling and per-module timing.
- `--append_profile_to_csv_file=<path>` redirects the averaged timings to
  `<path>.csv`. In a multi-node run the file name is prefixed with the task id so
  each node writes its own file (no collisions on a shared filesystem).
- The trailing positional arguments are the HLO files to run (a glob expands to
  one module per file).

### Automated: `run_hlo_eval.sh`

`run_hlo_eval.sh` (in this directory) packages everything below — leaf discovery,
per-module partition-count detection, the Shardy / uninitialized flags, device
selection and per-leaf CSV naming — behind three arguments:

```bash
./run_hlo_eval.sh <hlo_runner_main> <hlo_path> <out> [num_repeats]
```

- `<hlo_runner_main>` — the built binary.
- `<hlo_path>` — the `hlo_eval_tools` root, **or** any subtree (a single category
  or model dir), **or** a single leaf dir, **or** a single `.txt`/`.hlo` module
  (or `.mlirbc` artifact, see
  [StableHLO portable artifacts](#stablehlo-portable-artifacts-input_formatstablehlo)).
  Every `training/` and `inference/<N>gpu/` leaf beneath it is profiled; empty
  leaves (e.g. `alphafold3/training`) are skipped.
- `<out>` — a **directory** (one CSV per leaf, e.g.
  `large_language_models_llama3_8b_inference_8gpu.csv`) **or** a path ending in
  `.csv` (all results append into that single file).
- `[num_repeats]` — executions per module (default 20; the warmup is skipped).

```bash
# Whole suite -> one CSV per model+workload under results/
./run_hlo_eval.sh /tf/xla/bazel-bin/xla/tools/multihost_hlo_runner/hlo_runner_main \
  hlo_eval_tools results

# Narrow the scope to one category, one model, or one leaf:
./run_hlo_eval.sh …/hlo_runner_main hlo_eval_tools/vision_diffusion results
./run_hlo_eval.sh …/hlo_runner_main hlo_eval_tools/large_language_models/llama3_8b results
./run_hlo_eval.sh …/hlo_runner_main hlo_eval_tools/large_language_models/llama3_8b/inference/8gpu results
```

For each leaf the script reads `num_partitions=N` from the first module and, when
`N>1`, adds `--num_partitions=N --use_spmd_partitioning --use_shardy_partitioner` and sets
`HIP_VISIBLE_DEVICES`/`CUDA_VISIBLE_DEVICES=0..N-1` (N GPUs must be visible). It
always passes `--hlo_argument_mode=uninitialized`, **disables HIP command buffers**
(see below), prints a summary of profiled / skipped / failed leaves, and exits
non-zero if any leaf failed (so you can re-run just those by pointing at the leaf).

Behavior is tunable with environment variables:

| Variable | Default | Effect |
|---|---|---|
| `CMD_BUFFER` | `off` | `off` adds `XLA_FLAGS=--xla_gpu_enable_command_buffer=`, disabling XLA's HIP command buffers (graphs). **Required on ROCm 7.2.4**: with them enabled, ~half the models `SIGSEGV` in `libamdhip64`'s graph launch (`RocmCommandBuffer::LaunchGraph`). Set `CMD_BUFFER=on` to re-enable. |
| `RESUME` | `0` | `1` skips leaves whose CSV already exists (resume an interrupted run / re-run only the leaves that lack a CSV). |
| `ORDER` | `size` | `size` profiles smallest-HLO leaves first (fast models first, biggest last); `path` = alphabetical. |
| `ARG_MODE` | `uninitialized` | The runner's `--hlo_argument_mode`. |
| `SETTLE_SEC` | `2` | Seconds paused between runner processes so GPU memory is reclaimed (helps back-to-back multi-GPU runs). |
| `RUNNER_ARGS` | empty | Extra `hlo_runner_main` flags, word-split and appended after the ones built here, so they override them. For flags with no env of their own, e.g. `RUNNER_ARGS=--gpu_client_mem_fraction=0.9` to size the BFC pool (the default 0.75 of a ~144 GiB DPX device gives a 107.99 GiB pool). |
| `CAPTURE_RESOLVED_XLA_FLAGS` | `false` | `true` enables `gpu_compiler` VLOG(1) for the first runner process and records its resolved `DebugOptions`; later invocations retain normal logging. |
| `INPUT_FORMAT` | `hlo` | `hlo` profiles the `*.txt`/`*.hlo` modules; `stablehlo` profiles the `*.mlirbc` artifacts written by `convert_hlo_to_stablehlo.py` (see below). |
| `XLA_TRANSLATE`, `STABLEHLO_TRANSLATE` | next to the runner in the same `bazel-bin` | Tools used to lower `*.mlirbc` to HLO when the runner lacks `--input_format=stablehlo`. Build them at the runner's revision. |

### Per-leaf knobs (`hlo_eval.knobs`)

A leaf that only runs under particular flags can carry them next to its
modules, so every runner picks them up without the caller having to remember:

```
perf_tools/hlo_eval_tools/large_language_models/gemma3_4b/training/1gpu/
    module_0033.jit_train_step.before_optimizations.txt
    hlo_eval.knobs
```

`KEY = value` lines, `#` comments. Four keys are honoured — `XLA_FLAGS`,
`RUNNER_ARGS`, `RUNNER_ENV` and `SKIP` — and any other warns and is ignored, as
does a line with no `=`. The file is **parsed, never sourced** — it is corpus
data, not a script. For the flag keys the leaf's values are applied first and the
caller's environment is appended after, so both are last-wins and an explicit
`XLA_FLAGS=...` on the command line still overrides the file.
`run_hlo_eval.sh` prints a `knobs:` line whenever it applies one, and
`rbe_hlo_eval.sh` stages the file alongside the modules so it reaches RBE
workers too.

`RUNNER_ENV` is for settings that are neither an XLA debug flag nor
a runner flag (e.g. `XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB=128` to size the pinned
host pool).

`SKIP = <reason>` drops the leaf. **`RUN_SKIPPED=1` overrides it**, so a skip
is a default rather than a wall: re-testing on a bigger device, or after a
change meant to fix it, needs no edit to the corpus. A skipped leaf is
`SKIPPED` in `summary.tsv`, distinct from the `NO_DATA` of a leaf that tried
and failed — but note it still reports PASSED to Bazel, so count TSV rows, not
Bazel results, when checking coverage.


Thirty-one leaves carry knob files today: 27 under `large_language_models/`
and 4 under `physics_simulation/`. **The two groups skip for unrelated
reasons** — every LLM knob is about fitting a DPX device, while the four
`barkour` `training` ones are a illegal-address fault. Knob files are per device
count: a leaf's 1-GPU knob says nothing about its 8-GPU one, and in several
cases the two contradict each other outright. Counts: 12 at 1 GPU, 8 at 2,
5 at 4, 6 at 8.

#### 1 GPU (`large_language_models/`)

All eleven knobs below are about device memory, and all were written against
DPX/NPS2 workers (~143.99 GiB per device, so the runner's 0.75 default gives a
107.99 GiB pool). Six set flags to make a leaf fit, and five set `SKIP`. All
ten LLM training leaves except `flan_t5_large` OOM at the 0.75 default; with
these knobs the 1-GPU training suite runs 24 of 28 leaves. Each file records
the ladder behind its value:

| Leaf | Knob | Module | ms |
| --- | --- | --- | ---: |
| `gemma3_4b` | `XLA_FLAGS=--xla_gpu_memory_limit_slop_factor=85` | corpus | 1532 |
| `llama3_8b` | `RUNNER_ARGS=--gpu_client_mem_fraction=0.95` | **re-dump**, batch 4 | 1288 |
| `llama3_8b_fp8` | `RUNNER_ARGS=--gpu_client_mem_fraction=0.95` | corpus | 3184 |
| `deepseek2_16b` | `RUNNER_ARGS=--gpu_client_mem_fraction=0.95` | **re-dump**, bf16 + batch 1 | 719 |
| `qwen3_14b` | `RUNNER_ARGS=--gpu_client_mem_fraction=0.95` | **re-dump**, bf16 + batch 4 | 2280 |
| `qwen3_14b_fp8` | `RUNNER_ARGS=--gpu_client_mem_fraction=0.95` | **re-dump**, bf16 + batch 1 | 643 |

**Four of these leaves are reduced-memory re-dumps, not MaxText defaults**, because
their stock modules do not fit one DPX device under any setting tested. Their own
2/4/8-GPU siblings are still the stock configuration, so those four leaves are not
comparable with the rest of their series, and a perf history spanning the switch
steps for a configuration reason rather than a performance one.

`gemma3_4b` is the only leaf the slop factor reaches: its peak is activations
(43.36 GiB resident vs a 67.81 GiB request), so a trimmed scheduler budget fits it
in the stock pool — 90 misses by ~174 MiB, 80 also works but is slower. Everywhere
else **slop changes nothing**: measured over the full matrix (0.90/0.95/0.97 x
with/without slop=85), every other leaf returned a byte-identical failing request
with and without it. That is why the five fraction leaves carry no slop setting.

Prefer 0.95 over 0.97: the higher fraction recovers nothing extra, leaves only
~4 GiB for driver context, and makes `gp3_oss_20b` expand to fill the pool (its
request collapses from 11.87 GiB to 4.22 MiB).

Five leaves carry `SKIP` instead, because nothing recovers them on a DPX device.
With them skipped the whole 1-GPU suite — 28 inference and 28 training leaves —
runs with no failures:

| Leaf | Why it cannot fit |
| --- | --- |
| `mixtral_8x7b` `training/1gpu` | 56.02 GiB request invariant under mem_fraction 0.75-0.97, slop 80-95, batch 12->1 and seq 2048->512; bf16 reaches 142.99 GiB, still ~the whole device. Structural to the MoE path. |
| `mixtral_8x7b_fp8` `training/1gpu` | Same; fp8 applies to the matmuls, not the binding buffer. |
| `mixtral_8x7b` `inference/1gpu` | A larger pool makes it *worse*: 56.00+56.00=112 GiB at 0.75, but 112.00+56.00=168 GiB at 0.95. Not module contention — one prefill module alone needs ~168 GiB. |
| `gp3_oss_20b` `training/1gpu` | Resident grows to fill any pool (139.67 of 139.67 at 0.97, then dies on 4.22 MiB). bf16 makes it far worse (240.85 GiB total). |
| `gpt_j_6b` `training/1gpu` | ~96 GiB of fp32 weights/grads/adam at batch 4x128; an HF dump, so no MaxText knob applies. |

**Do not use `optimizer_memory_host_offload` to make these green.** It does fix
`gp3_oss_20b`'s device side (resident 127.77 -> 36.79 GiB), but XLA's host
offloader then converted 1222 instructions to *host compute* — the leaf would
stop measuring the GPU. Raising `XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB` to 256 GB
only moved the failure to a 156.89 GiB device request.

These five need a larger device (SPX rather than DPX) or more than one GPU, and
are the argument for keeping such a leg in the nightly.

#### 2, 4 and 8 GPUs (`large_language_models/`)

Sharding changes which leaves bind and why, so the knobs do not carry over.
All measured on Buildbarn `linux_x64_multigpu_8` (MI350X, DPX/NPS2), XLA
033c5976d6. Each knob below was verified on its own leaf; the 4- and 8-GPU
suites have not been re-run end to end since their last knobs landed:

| Leaf | 2 GPU | 4 GPU | 8 GPU |
| --- | --- | --- | --- |
| `gpt_j_6b` `training` | `RUNNER_ARGS=0.95` + host 128 GB | host 128 GB | *none needed* |
| `qwen3_14b` `training` | `RUNNER_ARGS=0.95` | — | — |
| `qwen3_14b_fp8` `training` | `RUNNER_ARGS=0.95` | — | — |
| `deepseek2_16b` `training` | **re-dump**, bf16 (no flag) | — | — |
| `llama3_8b` `training` | — | — | host 128 GB |
| `llama3_8b_fp8` `training` | — | — | host 128 GB |
| `gp3_oss_20b` `training` | `SKIP` | `SKIP` | `RUNNER_ARGS=0.95` |
| `mixtral_8x7b` `training` | `SKIP` | `SKIP` | `RUNNER_ARGS=0.95` |
| `mixtral_8x7b_fp8` `training` | `SKIP` | `SKIP` | `RUNNER_ARGS=0.95` |

Three things in that table are easy to get wrong:

- **`gp3_oss_20b` and the two mixtrals reverse at 8 GPUs.** At 1-4 GPUs a
  bigger pool made them *worse* (the request grew to absorb it), which is why
  they are skipped there; at 8 GPUs resident finally collapses and a 0.95 pool
  fits them. Do not propagate either conclusion across device counts.
- **The host-pool knob is not about device memory.** `gpt_j_6b` needs it at 2
  and 4 GPUs but not at 8; `llama3_8b`/`_fp8` need it only at 8. The failure
  is a pinned host staging buffer against the runner's 64 GB default, and it
  migrates between leaves as sharding changes transfer sizes.
- **`deepseek2_16b` `training/2gpu` is a re-dump, not stock**, so it is not
  comparable with its own 4/8-GPU siblings.

### Whole-corpus passes by device count

Wrappers that walk every model at one device count and summarise the result,
rather than being pointed at a single leaf.

| Script | Leaves |
| --- | --- |
| `run_inference.sh <gpus> <runner> <out> [repeats]` | `*/*/inference/<gpus>gpu` |
| `run_training.sh <gpus> <runner> <out> [repeats]` | `*/*/training/<gpus>gpu` (at `<gpus>=1`, any flat `*/*/training` too) |
| `run_perf.sh <gpus> <runner> <results-dir> [repeats]` | both of the above, plus a tar and a TSV summary |

All three take the device count as their first argument — `1`, `2`, `4` or
`8` — so one pass per count:

```bash
./run_perf.sh 1 …/hlo_runner_main results-1gpu
./run_perf.sh 2 …/hlo_runner_main results-2gpu
./run_perf.sh 4 …/hlo_runner_main results-4gpu
./run_perf.sh 8 …/hlo_runner_main results-8gpu
```

The nightly runs all four counts in one `rbe_hlo_eval.sh` pass and turns the
per-leaf CSVs into its TSV with `hlo_eval_tsv.sh`. It measures on BuildBarn's
`linux_x64_multigpu_8` pool, including the 1-GPU leaves: a benchmark only
compares with the runs before it when the same kind of worker measured it, and
the 8-GPU leaves need eight devices on one worker regardless.

**It cannot use `bazel run --run_under`** (what `run_perf_under.sh` is for).
`bazel run` executes the binary on the machine invoking it, whatever the
strategy flags say, and the CI runner has one GPU — so every 2/4/8-GPU leaf
fails there with only one device visible. Only the `sh_test` targets
`rbe_hlo_eval.sh` generates carry the pool routing, in their `exec_properties`.
`run_perf_under.sh` remains for local runs on a machine with the GPUs.

All of them delegate to `run_hlo_eval.sh`, which reads the partition count out
of each module and supplies `--num_partitions=N --use_spmd_partitioning
--use_shardy_partitioner` and `HIP_VISIBLE_DEVICES=0..N-1` itself; the wrappers
only choose the leaves. They honour the same `RESUME=1` default, so a partial
pass can be re-run, and they order leaves smallest-HLO-first so SDXL and SD1.5
land last.

`run_training.sh` skips any leaf whose modules do not actually carry
`num_partitions=<gpus>` rather than running it at the wrong device count, and
both warn up front if fewer GPUs are visible than asked for.

### On ROCm RBE: `rbe_hlo_eval.sh`

`rbe_hlo_eval.sh` runs `run_hlo_eval.sh` on the ROCm RBE GPU pools (Buildbarn,
`--config=rocm_rbe_dev`) with a hermetic ROCm, so no local GPU or ROCm install
is needed, only the Buildbarn client certificates in `/data/bb-rbe-*`.
`hlo_runner_main` is built from the XLA checkout given by `--xla`: a directory,
or a git ref that the script checks out detached into `worktrees/<ref>` of this
repository (fetching first for `<remote>/<branch>`, reused on later runs,
refused if it has local changes). Without `--xla`, the current directory must be
an XLA checkout.

```bash
git clone git@github.com:ROCm/xla.git ~/xla-dev-infra   # default branch: rocm-dev-infra
cd ~/xla-dev-infra
./perf_tools/hlo_eval_tools/rbe_hlo_eval.sh --xla rocm/main all -- --jobs=200   # 40 1-GPU leaves
./perf_tools/hlo_eval_tools/rbe_hlo_eval.sh --xla my-branch sdxl,vit inference/1gpu
./perf_tools/hlo_eval_tools/rbe_hlo_eval.sh --xla ~/xla all       # an existing checkout
```

The XLA worktrees share this clone's objects. To hide the generated
`_hlo_eval_rbe/` in them, run once:
`echo _hlo_eval_rbe/ >> "$(git rev-parse --git-common-dir)/info/exclude"`.

It generates a throwaway Bazel package per model in `<xla>/_hlo_eval_rbe/` with
one `sh_test` per leaf (depending on `hlo_runner_main` and the leaf's modules)
and runs all of them in one uncached `bazel test`, so they run concurrently as
pool capacity allows. ROCm is set as `dev_tools/run_test.sh` sets it: the
checkout's `rocm_redist.bzl` default tarball, `gfx950`, and
`rocm_configure.bzl`'s default RBE image and pools. On older branches whose
`.github/workflows/rocm_ci.yml` pins another tarball or image, pass the pins
after `--` (`--repo_env=ROCM_DISTRO_URL=... --repo_env=ROCM_DISTRO_HASH=...`,
`--repo_env=TF_ROCM_RBE_DOCKER_IMAGE=...`). The build also gets the action envs CI adds, so it hits CI's remote
cache: the `DOCKER_CACHEBUSTER`s from CI's image (update them from a nightly's
`xla-bep-*` artifact if the image changes) and the `XLA_FLAGS` of the
checkout's `run_xla_ci_build.sh`. The test itself sees only your `XLA_FLAGS`.
The build uses the checkout's default Bazel output base, the same one
`dev_tools/run_test.sh` uses, so the script allows one run at a time per XLA
checkout and refuses a second one. For an A/B, run both arms in one checkout
and switch commits (`git checkout --detach`) between runs; only what differs is
rebuilt. Both scripts pass the same ROCm settings, so switching between them
does not rerun the ROCm repository rule; a `--repo_env` ROCm override does, in
that run and the next one without it.

Results go to `hlo_eval_results/<xla commit>-<models>-<timestamp>/` in the
current directory: `run_info.txt` (XLA checkout and commit, ROCm tarball,
settings), per leaf `<model>/<leaf>/` with the kept `test.log` and CSV and every
attempt under `attempts/<k>/`, and `summary.tsv` with, per module, `n` timed samples, median, min, max, the IQR
sigma ((q75 - q25) / 1.349, % of median), the kept attempt, worker host and
status (`OK`, `NOISY`, `NO_DATA`). A leaf whose worst module exceeds `NOISY_PCT`
is rerun up to `RETRY_NOISY` times and the attempt with the smallest spread is
kept. Unlike stdev, the IQR sigma ignores single spikes and grows once more than
about a quarter of the samples are disturbed, before the median moves.
`hlo_eval_summarize.py <results dir> <results dir>...` compares runs.

| Variable | Default | Effect |
|---|---|---|
| `REPEATS`, `STAT` | `20`, `median` | Executions per module (the first is the warmup) and the CSV statistic. |
| `NOISY_PCT`, `RETRY_NOISY` | `2`, `1` | Noise threshold (% of median) and reruns of noisy leaves. |
| `FIRST` | (unset) | `FIRST=<model>[,<model>...]` runs those models' leaves in their own Bazel invocation, before the rest. Bazel gives no ordering control within one invocation, so this is the only way to say "on its own, first". For leaves that behave differently alone than in a full run — `gpt_j_6b` `training/2gpu` passes in isolation but fails on a pinned host staging buffer when scheduled alongside the others. Results land in the same round, so the summary is unchanged. |
| `MAX_GPUS` | `1` | Leaves needing more GPUs are skipped; 2+ GPU leaves use the `linux_x64_multi4` pool (unverified). |
| `XLA_OUTPUT_BASE` | the checkout's default | Bazel output base; set it if `$HOME` is on NFS. |
| `XLA_DIR` | `.` | Same as `--xla <dir>`. |
| `RESULTS_DIR`, `RBE` | see above, `rocm_rbe_dev` | Results directory and RBE config. |
| `CMD_BUFFER`, `ARG_MODE`, `SETTLE_SEC`, `RUNNER_ARGS`, `XLA_FLAGS` | `run_hlo_eval.sh`'s | Forwarded when set. |
| `REQUIRE_PARTITION` | (unset) | e.g. `DPX`: fail on a worker whose compute partition differs, before running. |

Measured on the Buildbarn single-GPU pool (MI350, DPX partitions; 4 runs of the
40 single-GPU leaves, about 5-6 minutes each with a warm cache):

- Suite geomean: every pair of runs agrees within 0.25% (most within 0.05%)
  once the pair's 3 largest per-module differences are dropped.
- Per module: median run-to-run range 1.1%, 90th percentile 4.4%. Some modules
  (`stable_diffusion_1_5` and `dit` inference, `clip`, `colabfold`) settle at a
  different level per run while each run is tight: autotuning or host
  differences, which the within-run spread cannot see.
- Some large-model leaves can run out of device memory on these partitions;
  they show up as `NO_DATA` on every run.
- All workers so far were `mi350x-gpu-dpx-*` hosts with "AMD Instinct MI350X
  VF" devices (DPX partitions). SPX and CPX have not been measured: absolute
  times, memory limits and noise differ between partition modes, so compare
  runs only within one mode. Each test logs the worker's partitioning from
  amdgpu/KFD sysfs (`device: compute_partition=... memory_partition=... cus=...
  xcc=... vram_gib=...`, `?` where not exposed); `hlo_eval_summarize.py`
  prints it and warns when compared runs differ, and `REQUIRE_PARTITION=DPX`
  makes a worker in another mode fail before running.

`rbe_hlo_eval.sh` passes `--rewind_lost_inputs`. Buildbarn has been serving
action results whose blobs it later evicted, which fails a build with `lost
inputs with digests`; the flag re-runs whatever produced the missing output
instead of giving up, so the cache stays usable and only the lost actions are
redone. Refusing cached results outright (`--noremote_accept_cached`) also works
but forfeits every cache hit, which is a full rebuild per run.

Claude Code: the `run-hlo-perf-rbe` skill in `.claude/skills/` covers running and
interpreting this; it loads automatically when Claude runs in this repository.
To use it elsewhere, link it once:
`ln -s ~/xla-dev-infra/.claude/skills/run-hlo-perf-rbe ~/.claude/skills/`.

### StableHLO portable artifacts (`INPUT_FORMAT=stablehlo`)

HLO text has no cross-version compatibility guarantee, so a module dumped by one
XLA release may not parse on an older or newer `multihost_hlo_runner`. StableHLO
portable artifacts (versioned VHLO bytecode) load for 5 years backward and 2
years forward, as long as they are serialized for a StableHLO version no newer
than that of the oldest XLA that has to read them.

`convert_hlo_to_stablehlo.py` converts the collected modules. Build its tools at
the XLA revision that produced the HLO (`rocm-jaxlib-v0.10.2` for the current
corpus, see [Collected results](#collected-results)). The three
[reduced-memory 1-GPU](#reduced-memory-1-gpu-training-modules) artifacts were
instead produced by tools built at `033c5976d6`, which was first checked to
reproduce an untouched corpus artifact byte for byte:

```bash
bazel build -c opt //xla/hlo/translate:xla-translate //xla/mlir_hlo:mlir-hlo-opt \
  @stablehlo//:stablehlo-translate

python3 convert_hlo_to_stablehlo.py hlo_eval_tools \
  --xla-translate "$XLA/bazel-bin/xla/hlo/translate/xla-translate" \
  --mlir-hlo-opt "$XLA/bazel-bin/xla/mlir_hlo/mlir-hlo-opt" \
  --stablehlo-translate "$XLA/bazel-bin/external/+third_party_ext+stablehlo/stablehlo-translate"
```

(Under bzlmod the last tool lives in
`bazel-bin/external/+third_party_ext+stablehlo/`. Building these on RBE through
`dev_tools/run_test.sh` needs `--remote_download_toplevel`: the script passes
`--remote_download_minimal`, which leaves the linked binaries on the remote and
only `_objs/` locally.)

For every `<stem>.txt` / `<stem>.hlo` module it writes, next to it:

- `<stem>.mlirbc`, the portable artifact;
- `<stem>.mlirbc.meta`, a `key=value` sidecar with `num_partitions`, the
  target version, `strip_debuginfo` and the source module's sha256.

The default `--target` is `1.13.1`, the StableHLO version of
`rocm-jaxlib-v0.8.0`; lower it if an older runner has to read the artifacts.
Each artifact is read back, lowered to HLO again, and its per-computation
opcode counts are compared with the original (shardings and other attributes
are not compared). Modules are reported as `OK`, `DIFF` (converted, but
inspect before trusting its numbers), `SKIP` (already converted from the same
module with the same `--target` and `--strip-debuginfo`; `--force` redoes it)
or `FAIL`. Only pre-optimization HLO converts.

Profile the artifacts by setting `INPUT_FORMAT=stablehlo`:

```bash
INPUT_FORMAT=stablehlo ./run_hlo_eval.sh …/hlo_runner_main hlo_eval_tools results_stablehlo
```

- A runner with `--input_format=stablehlo` (openxla/xla@49468c7ea9; not in
  `rocm-jaxlib-v0.10.2` or earlier) reads the artifacts directly.
- With an older runner, the script first lowers each artifact to HLO with
  `stablehlo-translate --deserialize` and `xla-translate --stablehlo-to-hlo`.
  Both tools must come from the runner's own revision. By default they are
  looked up in the runner's `bazel-bin`; build them there with
  `bazel build -c opt //xla/hlo/translate:xla-translate @stablehlo//:stablehlo-translate`,
  or point `XLA_TRANSLATE` / `STABLEHLO_TRANSLATE` at them. A module that cannot
  be lowered fails its leaf.
- The CSV columns are named after the `.mlirbc` files, so write StableHLO runs
  to a separate output directory; appending them to a `.txt` CSV (or the other
  way round) fails the leaf.
- The multi-branch campaign builds both tools with every target and passes
  their paths to the script.

The two paths do not convert the artifacts the same way. A native runner uses
XLA's `ConvertStablehloToHlo`, which also recomposes CHLO ops and runs
StableHLO's target-independent simplifications before exporting HLO; the
fallback uses `xla-translate --stablehlo-to-hlo`. The converter's round-trip
check only covers the fallback, so its `OK` says nothing about the native path,
and timings of a native target against a fallback target (e.g. `upstream/main`
against the pinned control) also include that difference.

### Automated: XLA multi-branch campaign and HTML report

`run_hlo_eval.sh --branches` delegates to `run_xla_branch_eval.py`, which
automatically selects the pinned control, latest three stable release branches,
and `upstream/main`, builds `multihost_hlo_runner` for every target, and evaluates
the selected HLOs. After finalizing the manifest and restoring the source
checkout, the campaign automatically calls
`generate_xla_hlo_campaign_report.py` to convert its manifest, logs, and timing
CSVs into one self-contained HTML report. The report generator remains
independently callable for archived campaigns and report regeneration.

The two command formats are:

```bash
./run_hlo_eval.sh --branches \
  --xla-source-repo /path/to/clean/xla \
  --output-dir /path/to/new/output \
  [--hlo-path /path/to/hlo/or/subtree] \
  [--num-repeats 2] \
  [--targets-file /path/to/manual-targets.json] \
  [--bazel-output-user-root /path/to/bazel-cache]
```

```bash
python3 generate_xla_hlo_campaign_report.py \
  --campaign-dir <completed-output-dir> \
  [--output <report.html>]
```

- `--xla-source-repo` — a dedicated, clean XLA Git checkout used to build every
  configured revision; this option is campaign-specific.
- `--output-dir` — a new directory for the manifest, logs, and timing CSVs.
  The default report is `<output-dir>/full_campaign_report.html`.
- `--hlo-path` — forwarded as the existing `run_hlo_eval.sh` `<hlo_path>`
  argument; omit it to evaluate the complete `hlo_eval_tools` corpus.
- `--num-repeats` — forwarded as the existing `run_hlo_eval.sh`
  `[num_repeats]` argument (campaign default 2).
- `--targets-file` — optional complete manual target list. Omit it to select
  five targets automatically: the pinned control from the checked-in
  `xla_targets.json`, the latest three exact stable `rocm-jaxlib-v*` release
  branches at or after v0.10.2, and `upstream/main`.
- `--bazel-output-user-root` — optional Bazel startup path reused by every
  build and `bazel info` query. This supports ROCm-less containers whose
  hermetic TheRock installation is held in a dedicated Bazel cache.
- `--campaign-dir` — the completed or completed-with-failures directory
  previously passed as `--output-dir`; this standalone report option reads the
  campaign's manifest, logs, and CSVs.
- `--output` — optional report path; the default is
  `<campaign-dir>/full_campaign_report.html`. This option is report-specific.
- `xla_targets.json` — provides the immutable pinned control for automatic
  selection and remains a complete example for `--targets-file`. Every manual
  file must contain exactly one `control` and one or more `candidate` entries.

The campaign also reuses the evaluator environment controls documented above:
`ARG_MODE`, `CMD_BUFFER`, `ORDER` and `INPUT_FORMAT`. It currently sets
`SETTLE_SEC=0` while invoking `run_hlo_eval.sh`; campaign resume is not
provided by the evaluator's leaf-level `RESUME` setting.

Multi-branch campaigns set `CAPTURE_RESOLVED_XLA_FLAGS=true` for each target.
Direct positional runs keep the default `false` unless explicitly overridden.

For each runner invocation, `eval.log` records the inherited `XLA_FLAGS` and a
shell-quoted effective command. The command includes the allowlisted
`ROCR_VISIBLE_DEVICES`, `TF_XLA_FLAGS`, `HIP_VISIBLE_DEVICES`,
`CUDA_VISIBLE_DEVICES`, final `XLA_FLAGS`, runner arguments, HLO inputs, and CSV
output path.

In a ROCm-less container, `--config=rocm` installs the ROCm distribution under
Bazel's `local_config_rocm` repository. The generated runner has a relative
RUNPATH into that repository, so the campaign queries `execution_root` with the
same Bazel configuration and evaluates the HLOs from that working directory.
It does not require `/opt/rocm`, a hardcoded workspace hash, or a global
`LD_LIBRARY_PATH`. Runtime provenance resolves this XLA-selected path: a target
inside Bazel's `output_base` is hermetic, while a target outside it is system
ROCm.

When set, `ROCM_PATH`, `ROCM_DISTRO_URL`, `ROCM_DISTRO_HASH`,
`ROCM_DISTRO_LINKS`, `SYSROOT_DIST`, and `TF_ROCM_AMDGPU_TARGETS` are forwarded
to each Bazel invocation as repository environment. `THEROCK_VERSION` is recorded
as provenance when present.

Example — run all configured branches and generate the HTML report. The
following block is intended to be copied as one command sequence. Update the
four path variables for the local system. It evaluates the complete HLO corpus:

```bash
TOOLS=/path/to/perf-tools/perf_tools/hlo_eval_tools
XLA_SOURCE=/path/to/clean/xla
CAMPAIGN_DIR=/path/to/output/xla-hlo-campaign-$(date -u +%Y%m%dT%H%M%SZ)
BAZEL_OUTPUT_ROOT=/path/to/bazel-cache
export ROCM_PATH=
export ROCM_DISTRO_URL=https://rocm.example/path/to/therock-dist.tar.gz
export ROCM_DISTRO_HASH=<sha256>
export TF_ROCM_AMDGPU_TARGETS=gfx942

cd "$TOOLS"

campaign_rc=0
bash ./run_hlo_eval.sh --branches \
  --xla-source-repo "$XLA_SOURCE" \
  --output-dir "$CAMPAIGN_DIR" \
  --bazel-output-user-root "$BAZEL_OUTPUT_ROOT" \
  --num-repeats 2 || campaign_rc=$?

printf 'campaign exit code: %s\nreport: %s\n' \
  "$campaign_rc" "$CAMPAIGN_DIR/full_campaign_report.html"
```

Run a focused verification with a different campaign directory:

```bash
CAMPAIGN_DIR=/path/to/output/xla-hlo-focused-$(date -u +%Y%m%dT%H%M%SZ)

bash ./run_hlo_eval.sh --branches \
  --xla-source-repo "$XLA_SOURCE" \
  --output-dir "$CAMPAIGN_DIR" \
  --hlo-path "$TOOLS/vision_diffusion/efficientnet/inference/1gpu" \
  --bazel-output-user-root "$BAZEL_OUTPUT_ROOT" \
  --num-repeats 2
```

The campaign generates the report for both completed and
completed-with-failures runs. It exits `1` when any selected workload fails,
but the report remains available as the failure-triage artifact. Report
generation failure is an infrastructure error and exits `2`.

In `xla_targets.json`, a `null` commit resolves the configured revision at
campaign start; a full 40-character SHA pins an immutable target. Every target
must resolve to a distinct commit.

The XLA checkout must be clean and contain every Git remote named by the target
configuration. Target branches are fetched and resolved to immutable commits,
built with their ROCm CI Bazel configuration, and evaluated sequentially. The
original source branch is restored when the campaign finishes or is interrupted.

The campaign output layout is:

```text
<output-dir>/
  manifest.json
  full_campaign_report.html  # after report generation
  <target-slug>/
    build.log
    eval.log
    csv/
      <workload>.csv
```

`xla_targets.json` defines the automatic pinned control and can be supplied as a
complete manual target list. `manifest.json` is the durable record of what the
campaign actually resolved and executed. It contains:

- campaign timestamps and running/completed/interrupted status;
- automatic or manual target-selection mode and its source configuration;
- effective repeat, argument, command-buffer, ordering, and settle settings;
- host, ROCm version, visible GPU architecture, and device metadata;
- each target's role, label, revision, resolved commit ID, and output slug;
- each target's system or Bazel-hermetic ROCm runtime mode, plus cached ROCm
  version and visible GPU architecture when available;
- per-target build/evaluation exit codes, errors, and artifact paths;
- final report generation status, path, timestamp, or error;
- and the selected HLO workload/module inventory, including failed workloads that
  may not produce a CSV.

The manifest is written atomically before evaluation, updated after every
target, and finalized after source restoration. This preserves useful evidence
if a long campaign is interrupted and provides structured input for separate
analysis or report-generation tools. Timing rows remain in the workload CSVs;
the manifest does not duplicate them.

The final console summary reports each target's status, artifact paths, and the
manifest and report paths. Use the standalone report command above to
regenerate HTML later or write it to a different path.

The report shows system/evaluator configuration and an all-branch matrix of
resolved XLA GPU flags captured from each target's first compiled HLO. A Branch
selector narrows that matrix to one target. The report also includes branch
status, live-control-relative HLO performance, and a complete
cross-branch HLO status matrix, normalized failure signature overview, and
focused log/reproduction evidence. Performance selectors include only measured
HLOs, while failed and missing HLOs remain in the status and failure sections.
It is a post-processing tool and does not build XLA or rerun HLOs.

Set `ROCR_VISIBLE_DEVICES=<physical-device>` before the campaign command when a
specific physical GPU must be selected.

### Manual equivalent

The script automates exactly this loop — one CSV per model **and** workload:

```bash
# Auto-discover every training and inference/<N>gpu leaf and write one CSV each,
# e.g. results/large_language_models_llama3_8b_inference_8gpu.csv.
# The partition count is read from each module's header (num_partitions=N), so
# this correctly handles both the multi-GPU inference leaves and the 8-GPU LLM
# training modules; N GPUs must be visible for the multi-GPU runs.
for leaf in hlo_eval_tools/*/*/training hlo_eval_tools/*/*/inference/*gpu; do
  files=("$leaf"/*.txt)
  # Skip empty leaf dirs (e.g. gemma3_4b/inference/8gpu).
  [ -e "${files[0]}" ] || continue
  n=$(grep -oE 'num_partitions=[0-9]+' "${files[0]}" | head -1 | cut -d= -f2)
  n=${n:-1}
  spmd=""; [ "$n" -gt 1 ] && spmd="--num_partitions=$n --use_spmd_partitioning --use_shardy_partitioner"
  csv="results/$(echo "${leaf#hlo_eval_tools/}" | tr '/' '_')"
  ./multihost_hlo_runner \
    --device_type=gpu $spmd --hlo_argument_mode=uninitialized \
    --profile_execution=true \
    --append_profile_to_csv_file="$csv" \
    "${files[@]}"
done
```

## CSV output

The CSV writer accumulates the per-file **averaged** execution time (the warmup
repeat is skipped) and writes it on process exit:

- **First run (new file):** writes a header row — a `Datetime` column followed by
  one column per HLO file. Common directory prefixes are stripped from the
  filenames to keep the header concise.
- **Subsequent runs (existing file):** appends one data row with the run
  timestamp and the timing values formatted to 4 significant figures (e.g.
  `3.142ms`).
- HLO files are kept in a stable sorted order so the header and every data row
  line up column-for-column.

For runners without `--append_profile_to_csv_file` (or without
`--profile_csv_statistic` while `STAT` is set), `run_hlo_eval.sh` writes the
row itself from the runner's `## Execution time` output, matching cells to the
header by name (modules without a timing get an empty cell). The runner
matches them by position, so after a run that fails partway its row no longer
fits the header; the script then fails the leaf. Move such a CSV aside before
appending further runs to it.

Example — real output from profiling `llama3_8b` 8-GPU inference on MI350X with
`hlo_runner_main` built at `rocm-jaxlib-v0.10.2`, partitioned
(`results/large_language_models_llama3_8b_inference_8gpu.csv`):

```
Datetime,module_0035.jit__prefill_jit.before_optimizations.txt,module_0090.jit__generate_jit.before_optimizations.txt
2026-12-02 18:17:49, 16.05ms, 13.77ms
```

Each subsequent run appends another dated row with the same columns, so
re-profiling on a new ROCm / XLA build lets you diff the per-module timings over
time. As another real data point from the same build, the `imagenette`
(ResNet-18) inference module measured **2.154ms on 1 GPU** and **3.949ms on 2
GPUs**: for a model this small the FSDP all-gathers of the 2-GPU module cost more
than they save. Without partitioning the 2-GPU module measured 2.161ms, the
1-GPU time, because each device then runs the whole module.

Because each row is timestamped and appended to the same file, the CSV can be
loaded directly into pandas/Excel and pivoted by date (or annotated with the
ROCm/XLA version under test) to spot per-module regressions over time.

## Regression workflow

1. Dump the pre-optimization HLO for each model's training and inference
   workloads and store it under the matching
   `hlo_eval_tools/<category>/<model>/{training,inference}/` directory.
2. On each ROCm version / XLA revision you want to compare, build
   `multihost_hlo_runner` against it.
3. Run the suite with identical flags, appending into the **same** per-model CSVs.
4. Compare rows across timestamps (or versions) to see which HLO modules got
   faster or slower.
5. For an XLA-side regression, bisect the module that moved down to the commit
   that caused it — see below.

### Bisecting to a commit: `bisect_run.sh`

The suite tells you *which* module regressed between two revisions;
`bisect_run.sh` tells you *which commit* did it. It is a
[`git bisect run`](https://git-scm.com/docs/git-bisect) script: for every
revision git picks, it builds `hlo_runner_main`, replays the module(s) named,
and reports one verdict, converging on the first bad commit in `log2(range)`
steps.

```bash
cd /path/to/your/xla-checkout          # the tree to bisect, never this repo
git bisect start <bad-rev> <good-rev>
git bisect run /path/to/perf_tools/hlo_eval_tools/bisect_run.sh \
    --module /path/to/perf_tools/hlo_eval_tools/large_language_models/flan_t5_large/inference/1gpu/module_0199.jit_predict_step.before_optimizations.mlirbc \
    --threshold 12 --trials 3 \
    --autotune-cache /path/to/merged-autotune.textproto \
    --disk-cache "$BAZEL_DISK_CACHE" \
    --tsv bisect-log.tsv --keep-logs bisect-logs
```

`--help` documents every flag and exit code. `--dry-run` prints the exact bazel
and runner command lines and exits without touching anything — worth doing
first, not least to check that the ROCm source matches how that checkout was
last built, since a mismatch re-fetches `local_config_rocm` and rebuilds
everything ROCm-dependent at the first revision.

| `--mode` | A revision is BAD when | Typical use |
|---|---|---|
| `time` (default) | the metric is `>= --threshold` ms | perf regression |
| `status` | the runner exits non-zero | crash, compile error, CHECK failure |
| `grep` | the output matches `--pattern` | one specific error, ignoring others |

`--invert` flips which side is bisect's "bad", so the same script finds the
commit that *fixed* or *sped up* something; start the bisect the other way round
in that case. Revisions that cannot answer the question — failed to build,
missing or partial timings, a runner too old for `--input_format=stablehlo` —
are skipped rather than blamed.

The metric is the sum of the per-module medians, so several modules run in one
process under a single `--input_format` and must share one. `--num-repeats` and
`--warmup` set the median within a process, `--trials` with `--trial-agg`
aggregates across processes, and `--autotune-cache` is what keeps the number
comparable between revisions. Pick the threshold by measuring both endpoints
first (`--threshold 0` prints the metric and calls everything BAD), then set it
midway between the two medians; if that gap is not clearly larger than the
run-to-run spread, the bisect cannot resolve it.

`--tsv` appends one row per revision — `rev metric_ms samples trials build_s
verdict detail` — so the measurement behind every verdict stays auditable.

## Collected results

Profiling results are **not checked in**. Produce them with `run_hlo_eval.sh`
(or `rbe_hlo_eval.sh` on RBE), which writes one CSV per model+workload leaf
named after its path, e.g.
`large_language_models_llama3_8b_inference_8gpu.csv`, with a provenance header
recording the build.

Two findings from the previous checked-in run are worth carrying forward:

- **Pass `--use_spmd_partitioning`.** That run passed `--num_partitions=N
  --use_shardy_partitioner` without it, so its multi-GPU numbers were
  unpartitioned — every device ran the whole module. On `llama3_8b` 8-GPU
  inference that was 28.96 / 34.85 ms (prefill / generate) unpartitioned
  against 16.05 / 13.77 ms partitioned. `run_hlo_eval.sh` passes all three
  flags; see [Usage](#usage).
- **Training-step time per model**, measured partitioned on MI350X
  (`--num_partitions=8 --use_spmd_partitioning --use_shardy_partitioner`,
  `--num_repeats=5`), ROCm 7.2.4 / `rocm-jaxlib-v0.10.2`:

| Model | BF16 | FP8 |
| --- | ---: | ---: |
| `llama3_8b` | 2173 ms | 1936 ms |
| `qwen3_14b` | 3813 ms | 3329 ms |
| `mixtral_8x7b` | 8582 ms | 6430 ms |
| `deepseek2_16b` | 3710 ms | |
| `gemma3_4b` | 1076 ms | |
| `gp3_oss_20b` | 5811 ms | |

Those numbers predate the 1/2/4/8 re-dump of the whole corpus, so treat them as
historical reference rather than a baseline for the current modules.

## Known build limitations (ROCm 7.2.4 / rocm-jaxlib-v0.10.2)

On the validated build, **105 of 117** non-empty leaves profiled successfully with
the multi-GPU modules unpartitioned. The 12 failures:

- **`mixtral_8x7b`** (inference 1/2/4/8gpu + training) — `RESOURCE_EXHAUSTED`: the
  `jit__prefill_jit` op needs a single **173.9 GiB** allocation, which does not fit
  a device.
- **8-GPU LLM `training`** (`deepseek2_16b`, `gemma3_4b`, `gp3_oss_20b`,
  `llama3_8b`, `qwen3_14b`) — `SIGSEGV` at execution.
- **`alphafold3` inference 2gpu / 8gpu** — `SIGSEGV` in
  `xla::gpu::CustomKernelThunk` (a custom GPU kernel inside the evoformer
  while-loops).

Partitioned, all six 8-GPU MaxText training modules and the three FP8 ones run on
this build. The first run of the BF16 `mixtral_8x7b` module hung in RCCL clique
initialization (all eight threads had joined; no progress for 22 minutes) and a
second run passed. The flags do not touch the `mixtral_8x7b` 1-GPU
inference leaf; the multi-GPU `mixtral_8x7b` and `alphafold3` inference leaves have
not been rerun partitioned.

Two distinct backend bugs were found. The first — HIP command buffers crashing in
`libamdhip64` (`RocmCommandBuffer::LaunchGraph`) — is worked around by the default
`CMD_BUFFER=off` and recovered ~40 models. The second, the per-kernel `alphafold3`
crash, was seen in unpartitioned runs; whether it persists partitioned has not been
checked.

### Command buffers: which models require them OFF

The first bug is model-specific. With command buffers **enabled** (the XLA
default), these models `SIGSEGV` at execution and therefore require
`CMD_BUFFER=off` (i.e. `--xla_gpu_enable_command_buffer=`) — verified per model by
running `inference/1gpu` with command buffers on:

| Category | Models that **require command buffers OFF** |
|---|---|
| multimodal | `cappa`, `lit`, `paligemma`, `siglip` |
| vision_diffusion | `clip`, `detr`, `dit`, `mlp_mixer`, `sdxl`, `stable_diffusion_1_5`, `vit` |
| science | `alphafold3`, `colabfold` |
| large_language_models | `gpt_j_6b`, `flan_t5_large` |

> **Fixed in TheRock ROCm nightlies.** These failures are fixed by CLR commit
> [`a9dad6342cd`](https://github.com/ROCm/rocm-systems/commit/a9dad6342cdf0ad3ec74d8cd9d103a8ee15b4e78)
> ([ROCm/rocm-systems#12274](https://github.com/ROCm/rocm-systems/pull/12274)), available since nightly
> `10.3.0a20261103`. With it and MIOpen
> [ROCm/rocm-libraries#12265](https://github.com/ROCm/rocm-libraries/pull/12265) (since `10.3.0a20261104`),
> every model above runs with command buffers ON on gfx950. These nightlies are development builds of TheRock
> `main` (rocm-systems and rocm-libraries `develop`), not a 10.3 release candidate.

These run fine **with command buffers ON** (the flag is not required, but the
default `CMD_BUFFER=off` is harmless for them):

| Category | Models that work with command buffers ON |
|---|---|
| large_language_models (MaxText) | `deepseek2_16b`, `gemma3_4b`, `gp3_oss_20b`, `llama3_8b`, `qwen3_14b` |
| vision_diffusion (Flax) | `resnet50`, `efficientnet`, `imagenette` |

`mixtral_8x7b` is unaffected by this flag — it hits the OOM above regardless.
Because the split is model-dependent and disabling command buffers is harmless for
the models that don't need it, `run_hlo_eval.sh` disables them **globally** by
default (`CMD_BUFFER=off`).
