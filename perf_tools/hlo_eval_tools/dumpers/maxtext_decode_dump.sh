#!/usr/bin/env bash
# Dump MaxText prefill/generate inference HLO at a given device count.
#
#   maxtext_decode_dump.sh <maxtext_checkout> <venv_python> <tokenizer> \
#                          <model_name> <num_devices> <dump_dir> [extra args...]
#
# Produces the `jit__prefill_jit` and `jit__generate_jit` modules that the
# `large_language_models/*/inference/<N>gpu/` leaves hold. Verified against the
# committed BF16 llama3_8b modules: prefill 14 params / 627 ops and generate
# 23 params / 781 ops, both reproduced with a zero-difference opcode histogram.
#
# Config pinned from those modules: `padded_tokens s32[64]` gives
# max_prefill_predict_length=64, the bf16[1,1984,...] cache gives
# max_target_length=2048, and shapes are batch 1. Inference for these models is
# tensor-parallel, so the device count goes to ici_tensor_parallelism.
#
# Setup notes that cost real debugging time:
#
#   * JetStream is required and the PyPI `google-jetstream` is years stale.
#     Install the commit MaxText pins, from
#     src/dependencies/requirements/requirements.txt.
#   * transformers needs huggingface-hub <2.0; a stray 2.x in the venv breaks
#     the import with a confusing message.
#   * decode.py tokenizes a prompt, and the Llama tokenizer repo is gated. Any
#     public sentencepiece model works: the tokenizer only decides the prompt's
#     token ids, not the HLO structure.
#
# gemma3_4b's 8-GPU modules need the model modified, because stock gemma3-4b
# has 4 KV heads and 8-way tensor-parallel cannot shard them. MaxText refuses a
# bare override, so both flags are required:
#
#     override_model_config=True base_num_kv_heads=8
#
# That makes the model full MHA and so NOT comparable with its 1/2/4-GPU
# modules; see the README's collection-status note.
#
# fp8 is refused by this entry point. decode.py asserts against it outright:
#
#     assert config.quantization != "fp8",       "... not supported in decode.py yet"
#     assert config.quantization != "nanoo_fp8", "... not supported in decode.py yet"
#
# The guard is decode.py's alone, not a limit of the engine: decode_multi.py
# builds the same MaxEngine without it and does emit genuinely quantized
# modules under quantization=fp8. It forces per_device_batch_size>=5 though
# (hardcoded _NUM_STREAMS=5), so its modules are not shape-comparable with the
# batch-1 ones here, which is why the corpus's three FP8 variants stay
# training-only. See the README's collection-status caveats.
set -uo pipefail

MT=$1 PY=$2 TOKENIZER=$3 MODEL=$4 NDEV=$5 DUMP=$6
shift 6

rm -rf "$DUMP"; mkdir -p "$DUMP"
cd "$MT" || exit 2

export PYTHONPATH=src
export JAX_ENABLE_COMPILATION_CACHE=false   # a cache hit would skip the dump
export XLA_FLAGS="--xla_dump_to=$DUMP --xla_dump_hlo_as_text --xla_force_host_platform_device_count=$NDEV"

exec "$PY" -m maxtext.inference.decode \
  src/maxtext/configs/base.yml \
  run_name=dump \
  base_output_directory="$DUMP/_out" \
  hardware=cpu \
  skip_jax_distributed_system=true \
  enable_checkpointing=false \
  jax_cache_dir="" \
  attention=dot_product \
  model_name="$MODEL" \
  tokenizer_path="$TOKENIZER" \
  tokenizer_type=sentencepiece \
  per_device_batch_size=1 \
  max_prefill_predict_length=64 \
  max_target_length=2048 \
  ici_fsdp_parallelism=1 \
  ici_tensor_parallelism="$NDEV" \
  "$@"
