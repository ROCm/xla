# Source — `gp3_oss_20b`

MaxText **gpt-oss 20B**, a mixture-of-experts decoder-only transformer. The
directory name does not match the model name; the model is `gpt-oss-20b`.

| | |
| --- | --- |
| Upstream | [AI-Hypercomputer/maxtext](https://github.com/AI-Hypercomputer/maxtext) at [`87331f618a`](https://github.com/AI-Hypercomputer/maxtext/commit/87331f618a942660356a4958a64b27a88fdf0e80) (2026-06-26; the Linen model is its default) |
| Model config | `model_name=gpt-oss-20b` (`src/maxtext/configs/models/gpt-oss-20b.yml`) |
| Lowered with | `jax`/`jaxlib` 0.10.2, `flax` 0.12.7, `optax` 0.2.8, `absl-py` 2.5.0 — MaxText's `base_requirements` resolved as of 2026-07-09 |
| Modules | `training/{1,2,4,8}gpu`, `inference/{1,2,4,8}gpu` |

Weights are randomly initialised and the batch is synthetic: the corpus is
compilation-only, so no checkpoint or dataset is involved.

## `training/`

`maxtext.trainers.pre_train.train`, one step, synthetic data, FSDP over the
device count. **`sparse_matmul=false` is required**: MaxText's default MoE path
is a Pallas megablox kernel that lowers only in interpret mode on CPU, and the
checked-in modules do not use it either — they carry no Pallas custom call and
no `ragged-dot`, only plain `dot`.

```sh
PYTHONPATH=src JAX_ENABLE_COMPILATION_CACHE=false \
XLA_FLAGS="--xla_dump_to=<dir> --xla_dump_hlo_as_text" \
python -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml \
  run_name=dump base_output_directory=<out> dataset_type=synthetic \
  enable_checkpointing=false jax_cache_dir="" steps=1 attention=dot_product \
  hardware=gpu model_name=gpt-oss-20b sparse_matmul=false
```

`8gpu` was dumped on GPU as above. The `1/2/4gpu` leaves were added later from
the same revision, lowered on the **CPU** backend instead — add
`--xla_force_host_platform_device_count=N` to `XLA_FLAGS` and swap in
`hardware=cpu skip_jax_distributed_system=true` (MaxText's CPU path otherwise
expects XPK's `JOB_INDEX`/`PROCESSES_IN_JOB`).

`training/1gpu` is at the corpus defaults — no reduced-memory re-dump fits this
model (139.6 GiB at fp32/batch 1, and *more* at bf16/batch 1), so the leaf is
too large to replay on one DPX-sized device.

## `inference/`

`maxtext.inference.decode`, **tensor-parallel** over the device count, which
yields the `jit__prefill_jit` and `jit__generate_jit` modules the leaves hold:

```sh
PYTHONPATH=src JAX_ENABLE_COMPILATION_CACHE=false \
XLA_FLAGS="--xla_dump_to=<dir> --xla_dump_hlo_as_text --xla_force_host_platform_device_count=N" \
python -m maxtext.inference.decode src/maxtext/configs/base.yml \
  run_name=dump base_output_directory=<out> hardware=cpu \
  skip_jax_distributed_system=true enable_checkpointing=false jax_cache_dir="" \
  attention=dot_product model_name=gpt-oss-20b sparse_matmul=false \
  tokenizer_path=<any sentencepiece model> tokenizer_type=sentencepiece \
  per_device_batch_size=1 max_prefill_predict_length=64 max_target_length=2048 \
  ici_fsdp_parallelism=1 ici_tensor_parallelism=N
```

See [`../../README.md`](../../README.md) for the corpus-wide provenance note.
