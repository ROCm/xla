#!/usr/bin/env bash
# Dump a MaxText train_step HLO at a given device count.
#
#   maxtext_train_dump.sh <maxtext_checkout> <venv_python> <model_name> \
#                         <num_devices> <dump_dir> [extra maxtext args...]
#
# e.g. ... llama3.1-8b 1 /tmp/llama_1gpu
#      ... mixtral-8x7b 1 /tmp/mixtral_1gpu sparse_matmul=false
#      ... llama3.1-8b 1 /tmp/llama_fp8 quantization=fp8
#
# Environment: MaxText at 87331f618a with its base_requirements resolved as of
# 2026-07-09, and jax/jaxlib pinned to 0.10.2 (see the README's "FP8 training
# modules" section, which documents the original 8-GPU runs).
#
# Notes that cost real debugging time:
#
#   * `skip_jax_distributed_system=true` is required. MaxText's `hardware=cpu`
#     path calls initialize_jax_for_cpu(), which reads XPK's JOB_INDEX /
#     JOB_COMPLETION_INDEX / PROCESSES_IN_JOB and dies without them.
#
#   * The MoE models (deepseek2, gpt-oss, mixtral) need `sparse_matmul=false`.
#     The default MoE path is a Pallas megablox kernel, which lowers only in
#     interpret mode on the CPU backend -- and the checked-in 8-GPU modules do
#     not use it either: they carry no Pallas custom call and no `ragged-dot`,
#     only plain `dot`.
#
#   * The HLO is written when XLA begins compiling, well before the step runs,
#     so the caller can kill this once the jit_train_step module appears rather
#     than waiting for a 47B model to execute.
set -uo pipefail

MT=$1 PY=$2 MODEL=$3 NDEV=$4 DUMP=$5
shift 5

rm -rf "$DUMP"; mkdir -p "$DUMP"
cd "$MT" || exit 2

export PYTHONPATH=src
export JAX_ENABLE_COMPILATION_CACHE=false   # a cache hit would skip the dump
export XLA_FLAGS="--xla_dump_to=$DUMP --xla_dump_hlo_as_text --xla_force_host_platform_device_count=$NDEV"

exec "$PY" -m maxtext.trainers.pre_train.train \
  src/maxtext/configs/base.yml \
  run_name=dump \
  base_output_directory="$DUMP/_out" \
  hardware=cpu \
  skip_jax_distributed_system=true \
  dataset_type=synthetic \
  enable_checkpointing=false \
  jax_cache_dir="" \
  steps=1 \
  attention=dot_product \
  model_name="$MODEL" \
  "$@"
