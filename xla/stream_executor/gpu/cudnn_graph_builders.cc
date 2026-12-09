/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// The graphs of scaled dot product attention, forward and backward, for the
// libraries that implement the cuDNN frontend API: cuDNN, and hipDNN on ROCm
// devices. The graphs that only cuDNN has are with its DNN plugin
// (cuda_dnn.cc).

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "third_party/cudnn_frontend/include/cudnn_frontend.h"
#include "third_party/gpus/cudnn/cudnn_version.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/cuda/cudnn_frontend_helpers.h"
#include "xla/stream_executor/cuda/cudnn_sdpa_score_mod.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/engine_options.h"
#include "xla/stream_executor/gpu/cudnn_graph.h"

namespace stream_executor {
namespace gpu {

namespace {

cudnn_frontend::DataType_t ToCudnnFrontendDataType(dnn::DataType data_type) {
  switch (data_type) {
    case dnn::DataType::kFloat:
      return cudnn_frontend::DataType_t::FLOAT;
    case dnn::DataType::kDouble:
      return cudnn_frontend::DataType_t::DOUBLE;
    case dnn::DataType::kHalf:
      return cudnn_frontend::DataType_t::HALF;
    case dnn::DataType::kInt8:
      return cudnn_frontend::DataType_t::INT8;
    case dnn::DataType::kInt32:
      return cudnn_frontend::DataType_t::INT32;
    case dnn::DataType::kInt64:
      return cudnn_frontend::DataType_t::INT64;
    case dnn::DataType::kBF16:
      return cudnn_frontend::DataType_t::BFLOAT16;
    case dnn::DataType::kF8E4M3FN:
      return cudnn_frontend::DataType_t::FP8_E4M3;
    case dnn::DataType::kF8E5M2:
      return cudnn_frontend::DataType_t::FP8_E5M2;
    default:
      LOG(FATAL) << "Invalid DNN data type: " << static_cast<int>(data_type);
  }
}

// Sets the SM version in the cuDNN graph. Without this, cuDNN will fallback to
// querying the GPU, which doesn't work for deviceless compilation. Only a
// CUDA device has one.
void SetGraphSmVersion(cudnn_frontend::graph::Graph& graph,
                       const DeviceDescription& gpu_device_info) {
  if (const CudaComputeCapability* cc =
          gpu_device_info.gpu_compute_capability().cuda_compute_capability()) {
    graph.set_sm_version(cc->major * 10 + cc->minor);
  }
}

void FixDimsForRaggedOffset(std::vector<int64_t>& dims, int max_reg_per_batch) {
  dims[0] *= max_reg_per_batch;
}

absl::StatusOr<CudnnGraph> BuildFlashAttentionOperationGraph(
    dnn::DnnSupport* dnn_support, const DeviceDescription& gpu_device_info,
    const dnn::MatmulTensorDescriptor& q_descriptor,
    const dnn::MatmulTensorDescriptor& k_descriptor,
    const dnn::MatmulTensorDescriptor& v_descriptor,
    const dnn::TensorDescriptor& o_descriptor,
    const std::optional<dnn::TensorDescriptor> bias_descriptor,
    const std::optional<dnn::TensorDescriptor> stats_descriptor,
    const std::optional<dnn::TensorDescriptor> page_table_k_descriptor,
    const std::optional<dnn::TensorDescriptor> page_table_v_descriptor,
    double scale, const bool use_dropout,
    const std::optional<double> dropout_rate, const dnn::FMHAMaskKind mask_type,
    const int sliding_window_length, const int max_seg_per_batch,
    ScoreModFunc* score_mod) {
  using cudnn_frontend::graph::Tensor_attributes;

#if CUDNN_VERSION >= 90000
  VLOG(4) << "\n q: " << q_descriptor.ToString()
          << "\n k: " << k_descriptor.ToString()
          << "\n v: " << v_descriptor.ToString()
          << "\n o: " << o_descriptor.ToString();
  if (bias_descriptor) {
    VLOG(4) << "\n bias: " << bias_descriptor->ToString();
  }
  if (stats_descriptor) {
    VLOG(4) << "\n stat: " << stats_descriptor->ToString();
  }

  cudnn_frontend::graph::Graph graph;
  dnn::DataType q_type = q_descriptor.type();
  dnn::DataType k_type = k_descriptor.type();
  dnn::DataType v_type = v_descriptor.type();
  dnn::DataType o_type = o_descriptor.type();
  if (!(q_type == k_type && k_type == v_type && v_type == o_type)) {
    return absl::InternalError("Input datatypes do not match");
  }
  cudnn_frontend::DataType_t ioDataType = ToCudnnFrontendDataType(q_type);

  graph.set_intermediate_data_type(cudnn_frontend::DataType_t::FLOAT)
      .set_io_data_type(ioDataType)
      .set_compute_data_type(cudnn_frontend::DataType_t::FLOAT);
  SetGraphSmVersion(graph, gpu_device_info);
  int64_t uid = 0;
  auto next_uid = [&]() -> int64_t { return CuDnnTensorUID(uid++); };

  bool is_paged_attention = page_table_k_descriptor.has_value() &&
                            page_table_v_descriptor.has_value();

  std::vector<int64_t> q_dims = q_descriptor.GetCudnnCompatibleDimensions(true);
  std::vector<int64_t> k_dims = k_descriptor.GetCudnnCompatibleDimensions(true);
  std::vector<int64_t> v_dims =
      v_descriptor.GetCudnnCompatibleDimensions(false);

  if (max_seg_per_batch > 1) {
    FixDimsForRaggedOffset(q_dims, max_seg_per_batch);
    FixDimsForRaggedOffset(k_dims, max_seg_per_batch);
    FixDimsForRaggedOffset(v_dims, max_seg_per_batch);
  }

  std::shared_ptr<Tensor_attributes> q_tensor =
      graph.tensor(Tensor_attributes()
                       .set_name("Q")
                       .set_dim(q_dims)
                       .set_stride(q_descriptor.GetCudnnCompatibleStrides(true))
                       .set_uid(next_uid()));

  std::shared_ptr<Tensor_attributes> k_tensor =
      graph.tensor(Tensor_attributes()
                       .set_name("K")
                       .set_dim(k_dims)
                       .set_stride(k_descriptor.GetCudnnCompatibleStrides(true))
                       .set_uid(next_uid()));
  std::shared_ptr<Tensor_attributes> v_tensor = graph.tensor(
      Tensor_attributes()
          .set_name("V")
          .set_dim(v_dims)
          .set_stride(v_descriptor.GetCudnnCompatibleStrides(false))
          .set_uid(next_uid()));

  // Setting sdpa, and is_inference
  bool is_causal = mask_type == dnn::FMHAMaskKind::CAUSAL ||
                   mask_type == dnn::FMHAMaskKind::PADDING_CAUSAL;
  cudnn_frontend::graph::SDPA_attributes sdpa_options;
  sdpa_options.set_name("flash_attention")
      .set_is_inference(stats_descriptor == std::nullopt)
      .set_causal_mask(is_causal)
      .set_attn_scale(scale);

  // Setting bias
  if (bias_descriptor.has_value()) {
    cudnn_frontend::DataType_t dataType =
        ToCudnnFrontendDataType(bias_descriptor->type());
    auto bias_tensor =
        graph.tensor(Tensor_attributes()
                         .set_name("bias")
                         .set_dim(bias_descriptor->dimensions())
                         .set_stride(bias_descriptor->GetLogicalStrides())
                         .set_data_type(dataType)
                         .set_uid(next_uid()));
    sdpa_options.set_bias(bias_tensor);
  }
  // Setting actual seqlen
  bool is_padding = mask_type == dnn::FMHAMaskKind::PADDING ||
                    mask_type == dnn::FMHAMaskKind::PADDING_CAUSAL;

  if (is_padding || max_seg_per_batch > 1 || is_paged_attention) {
    // Get batch size
    auto b = q_dims[0];
    auto seq_q_tensor =
        graph.tensor(Tensor_attributes()
                         .set_name("seq_q")
                         .set_dim({b, 1, 1, 1})
                         .set_stride({1, 1, 1, 1})
                         .set_uid(next_uid())
                         .set_data_type(cudnn_frontend::DataType_t::INT32));
    auto seq_kv_tensor =
        graph.tensor(Tensor_attributes()
                         .set_name("seq_kv")
                         .set_dim({b, 1, 1, 1})
                         .set_stride({1, 1, 1, 1})
                         .set_uid(next_uid())
                         .set_data_type(cudnn_frontend::DataType_t::INT32));
    sdpa_options.set_padding_mask(true);
    sdpa_options.set_seq_len_q(seq_q_tensor);
    sdpa_options.set_seq_len_kv(seq_kv_tensor);
  }

  std::shared_ptr<Tensor_attributes> offset_q;
  if (max_seg_per_batch > 1) {
    // Get batch size
    auto b = q_dims[0];
    offset_q =
        graph.tensor(Tensor_attributes()
                         .set_name("offset_q")
                         .set_dim({b + 1, 1, 1, 1})
                         .set_stride({1, 1, 1, 1})
                         .set_uid(next_uid())
                         .set_data_type(cudnn_frontend::DataType_t::INT32));
    auto offset_kv =
        graph.tensor(Tensor_attributes()
                         .set_name("offset_kv")
                         .set_dim({b + 1, 1, 1, 1})
                         .set_stride({1, 1, 1, 1})
                         .set_uid(next_uid())
                         .set_data_type(cudnn_frontend::DataType_t::INT32));
    q_tensor->set_ragged_offset(offset_q);
    k_tensor->set_ragged_offset(offset_kv);
    v_tensor->set_ragged_offset(offset_kv);
  }

  if (is_paged_attention) {
    auto page_table_k = graph.tensor(
        Tensor_attributes()
            .set_name("page_table_k")
            .set_dim(page_table_k_descriptor->dimensions())
            .set_stride(page_table_k_descriptor->GetLogicalStrides())
            .set_uid(next_uid())
            .set_data_type(cudnn_frontend::DataType_t::INT32));

    auto page_table_v = graph.tensor(
        Tensor_attributes()
            .set_name("page_table_v")
            .set_dim(page_table_v_descriptor->dimensions())
            .set_stride(page_table_v_descriptor->GetLogicalStrides())
            .set_uid(next_uid())
            .set_data_type(cudnn_frontend::DataType_t::INT32));
    sdpa_options.set_paged_attention_k_table(page_table_k);
    sdpa_options.set_paged_attention_v_table(page_table_v);
    auto num_blocks_per_batch = page_table_v_descriptor->dimensions()[2];
    auto block_size = k_dims[2];
    sdpa_options.set_paged_attention_max_seq_len_kv(num_blocks_per_batch *
                                                    block_size);
  }
  // Setting seed and offset
  std::shared_ptr<Tensor_attributes> seed_tensor;
  std::shared_ptr<Tensor_attributes> offset_tensor;
  if (use_dropout) {
    // Skip setting UIDs: pass by value tensors go at the end.
    seed_tensor =
        graph.tensor(Tensor_attributes()
                         .set_name("seed")
                         .set_dim({1, 1, 1, 1})
                         .set_stride({1, 1, 1, 1})
                         .set_data_type(cudnn_frontend::DataType_t::INT64)
                         .set_is_pass_by_value(true));
    offset_tensor =
        graph.tensor(Tensor_attributes()
                         .set_name("offset")
                         .set_dim({1, 1, 1, 1})
                         .set_stride({1, 1, 1, 1})
                         .set_data_type(cudnn_frontend::DataType_t::INT64)
                         .set_is_pass_by_value(true));
    sdpa_options.set_dropout((float)dropout_rate.value(), seed_tensor,
                             offset_tensor);
  }

  if (sliding_window_length > 0) {
    sdpa_options.set_sliding_window_length(sliding_window_length);
  }

  if (score_mod) {
    ABSL_RETURN_IF_ERROR(score_mod->UpdateCudnnMap(graph, next_uid));
    sdpa_options.set_score_mod([=](Graph graph, Tensor score) -> Tensor {
      return score_mod->Forward(graph, score);
    });
  }
  // Add SDPA to the graph.
  auto [o_tensor, stats_tensor] =
      graph.sdpa(q_tensor, k_tensor, v_tensor, sdpa_options);

  auto o_dims = o_descriptor.dimensions();

  if (max_seg_per_batch > 1) {
    FixDimsForRaggedOffset(o_dims, max_seg_per_batch);
    o_tensor->set_ragged_offset(offset_q);
  }
  // Set output attributes.
  o_tensor->set_name("O")
      .set_output(true)
      .set_dim(o_dims)
      .set_stride(o_descriptor.GetLogicalStrides())
      .set_uid(next_uid());
  if (stats_descriptor.has_value()) {
    cudnn_frontend::DataType_t statsType =
        ToCudnnFrontendDataType(stats_descriptor->type());
    auto stat_dims = stats_descriptor->dimensions();
    auto stat_strides = stats_descriptor->GetLogicalStrides();
    stat_dims.push_back(1);
    stat_strides.push_back(1);
    stats_tensor->set_name("stats")
        .set_output(true)
        .set_data_type(statsType)
        .set_dim(stat_dims)
        .set_stride(stat_strides)
        .set_uid(next_uid());
  }
  if (seed_tensor != nullptr) {
    seed_tensor->set_uid(next_uid());
  }
  if (offset_tensor != nullptr) {
    offset_tensor->set_uid(next_uid());
  }
  CudnnGraph cudnnGraph(std::move(graph));
  ABSL_RETURN_IF_ERROR(
      cudnnGraph.Prepare(dnn_support, gpu_device_info,
                         EngineOptions{/*require_determinism=*/false,
                                       /*allow_tf32=*/true,
                                       /*require_command_buffer=*/false}));
  ABSL_RETURN_IF_ERROR(
      cudnnGraph.Build(dnn_support, gpu_device_info, /*plan_id=*/std::nullopt));

  VLOG(4) << "\b flash attention operation graph: " << cudnnGraph.Graph();
  return cudnnGraph;
#else
  return absl::UnimplementedError(
      "Cudnn flash attention only supported with Cudnn >= 9.0.0");
#endif
}

absl::StatusOr<CudnnGraph> BuildFlashAttentionBackwardOperationGraph(
    dnn::DnnSupport* dnn_support, const DeviceDescription& gpu_device_info,
    const dnn::MatmulTensorDescriptor& q_desc,
    const dnn::MatmulTensorDescriptor& k_desc,
    const dnn::MatmulTensorDescriptor& p_desc,
    const dnn::MatmulTensorDescriptor& v_desc,
    const dnn::MatmulTensorDescriptor& do_desc,
    const dnn::TensorDescriptor& dq_desc, const dnn::TensorDescriptor& dk_desc,
    const dnn::TensorDescriptor& dv_desc,
    const std::optional<dnn::TensorDescriptor> bias_descriptor,
    const std::optional<dnn::TensorDescriptor> dbias_descriptor,
    std::optional<double> dropout_rate, std::optional<int64_t> seed,
    double scale, bool use_dropout, bool use_bias, dnn::FMHAMaskKind mask_type,
    bool force_deterministic, const int sliding_window_length,
    const int max_seg_per_batch, ScoreModFunc* score_mod) {
#if CUDNN_VERSION >= 90000
  VLOG(4) << "\n q: " << q_desc.ToString() << "\n k: " << k_desc.ToString()
          << "\n p: " << p_desc.ToString() << "\n v: " << v_desc.ToString()
          << "\n do: " << do_desc.ToString() << "\n dq: " << dq_desc.ToString()
          << "\n dk: " << dk_desc.ToString() << "\n dv: " << dv_desc.ToString();

  using cudnn_frontend::graph::Tensor_attributes;
  cudnn_frontend::graph::Graph graph;
  SetGraphSmVersion(graph, gpu_device_info);
  if (!(q_desc.type() == k_desc.type() && k_desc.type() == p_desc.type() &&
        p_desc.type() == v_desc.type() && v_desc.type() == do_desc.type() &&
        do_desc.type() == dq_desc.type() && dq_desc.type() == dk_desc.type() &&
        dk_desc.type() == dv_desc.type())) {
    return absl::InternalError("Input datatypes do not match.");
  }

  auto ioDataType = ToCudnnFrontendDataType(q_desc.type());
  graph.set_compute_data_type(cudnn_frontend::DataType_t::FLOAT)
      .set_intermediate_data_type(cudnn_frontend::DataType_t::FLOAT)
      .set_io_data_type(ioDataType);

  // Get dims and strides
  std::vector<int64_t> q_dims = q_desc.GetCudnnCompatibleDimensions(false);
  std::vector<int64_t> k_dims = k_desc.GetCudnnCompatibleDimensions(false);
  std::vector<int64_t> v_dims = v_desc.GetCudnnCompatibleDimensions(true);
  std::vector<int64_t> p_dims = p_desc.GetCudnnCompatibleDimensions(false);
  std::vector<int64_t> p_strides = p_desc.GetCudnnCompatibleStrides(false);
  std::vector<int64_t> do_dims = do_desc.GetCudnnCompatibleDimensions(false);
  std::vector<int64_t> dq_dims = dq_desc.dimensions();
  std::vector<int64_t> dk_dims = dk_desc.dimensions();
  std::vector<int64_t> dv_dims = dv_desc.dimensions();
  std::vector<int64_t> stats_dims(p_dims.begin(), p_dims.end() - 1);
  stats_dims.push_back(1);
  // Divide every stride by the last dim value.
  std::vector<int64_t> stats_strides;
  stats_strides.reserve(p_strides.size());
  int64_t p_reduced_dim_len = p_dims.back();
  for (auto stride : p_strides) {
    stats_strides.push_back(stride / p_reduced_dim_len);
  }
  stats_strides[3] = 1;

  // Each of the B physical rows holds at most S tokens, so the packed total
  // token count is bounded by B * S. Declaring this to cuDNN avoids sizing the
  // workspace buffers that scale with the total token count (dQ_accum, and the
  // dK/dV full-head buffers for GQA/MQA) for the inflated B * max_seg_per_batch
  // batch dimension. Must be computed before the dims are fixed up below.
  const int64_t max_total_seq_len_q = q_dims[0] * q_dims[2];
  const int64_t max_total_seq_len_kv = k_dims[0] * k_dims[2];

  if (max_seg_per_batch > 1) {
    FixDimsForRaggedOffset(q_dims, max_seg_per_batch);
    FixDimsForRaggedOffset(k_dims, max_seg_per_batch);
    FixDimsForRaggedOffset(v_dims, max_seg_per_batch);
    FixDimsForRaggedOffset(p_dims, max_seg_per_batch);
    FixDimsForRaggedOffset(do_dims, max_seg_per_batch);
    FixDimsForRaggedOffset(dq_dims, max_seg_per_batch);
    FixDimsForRaggedOffset(dk_dims, max_seg_per_batch);
    FixDimsForRaggedOffset(dv_dims, max_seg_per_batch);
    FixDimsForRaggedOffset(stats_dims, max_seg_per_batch);
  }
  bool is_causal = mask_type == dnn::FMHAMaskKind::CAUSAL ||
                   mask_type == dnn::FMHAMaskKind::PADDING_CAUSAL;
  auto sdpa_backward_options =
      cudnn_frontend::graph::SDPA_backward_attributes()
          .set_name("flash_attention_backward")
          .set_causal_mask(is_causal)
          .set_attn_scale(scale)
          .set_compute_data_type(cudnn_frontend::DataType_t::FLOAT);

  int64_t uid = 0;
  auto next_uid = [&]() -> int64_t { return CuDnnTensorUID(uid++); };

  std::shared_ptr<Tensor_attributes> q =
      graph.tensor(Tensor_attributes()
                       .set_name("Q")
                       .set_dim(q_dims)
                       .set_stride(q_desc.GetCudnnCompatibleStrides(false))
                       .set_uid(next_uid())
                       .set_data_type(ioDataType));
  std::shared_ptr<Tensor_attributes> k =
      graph.tensor(Tensor_attributes()
                       .set_name("K")
                       .set_dim(k_dims)
                       .set_stride(k_desc.GetCudnnCompatibleStrides(false))
                       .set_uid(next_uid())
                       .set_data_type(ioDataType));
  std::shared_ptr<Tensor_attributes> v =
      graph.tensor(Tensor_attributes()
                       .set_name("V")
                       .set_dim(v_dims)
                       .set_stride(v_desc.GetCudnnCompatibleStrides(true))
                       .set_uid(next_uid())
                       .set_data_type(ioDataType));
  std::shared_ptr<Tensor_attributes> stats =
      graph.tensor(Tensor_attributes()
                       .set_name("stats")
                       .set_dim(stats_dims)
                       .set_stride(stats_strides)
                       .set_uid(next_uid())
                       .set_data_type(cudnn_frontend::DataType_t::FLOAT));
  std::shared_ptr<Tensor_attributes> dO =
      graph.tensor(Tensor_attributes()
                       .set_name("dO")
                       .set_dim(do_dims)
                       .set_stride(do_desc.GetCudnnCompatibleStrides(false))
                       .set_uid(next_uid())
                       .set_data_type(ioDataType));
  std::shared_ptr<Tensor_attributes> d_bias_tensor;
  if (use_bias) {
    DCHECK(bias_descriptor.has_value());
    cudnn_frontend::DataType_t dataType =
        ToCudnnFrontendDataType(bias_descriptor->type());
    auto bias_dims = bias_descriptor->dimensions();
    auto bias_strides = bias_descriptor->GetLogicalStrides();
    auto bias_tensor = graph.tensor(Tensor_attributes()
                                        .set_name("bias")
                                        .set_dim(bias_dims)
                                        .set_stride(bias_strides)
                                        .set_data_type(dataType)
                                        .set_uid(next_uid()));
    sdpa_backward_options.set_bias(bias_tensor);

    // shapes [1, 1, s, s], [1, h, s, s], [b, 1, s, s], [b, h, s, s] are
    // supported for dbias calculation.
    // Set UID later: this is the last output tuple element.
    if (dbias_descriptor.has_value()) {
      d_bias_tensor =
          graph.tensor(Tensor_attributes()
                           .set_name("dBias")
                           .set_dim(dbias_descriptor->dimensions())
                           .set_stride(dbias_descriptor->GetLogicalStrides()));
      sdpa_backward_options.set_dbias(d_bias_tensor);
    }
  }
  std::shared_ptr<Tensor_attributes> o =
      graph.tensor(Tensor_attributes()
                       .set_name("O")
                       .set_dim(do_dims)
                       .set_stride(do_desc.GetCudnnCompatibleStrides(false))
                       .set_uid(next_uid())
                       .set_data_type(ioDataType));

  // Setting actual seqlen
  bool is_padding = mask_type == dnn::FMHAMaskKind::PADDING ||
                    mask_type == dnn::FMHAMaskKind::PADDING_CAUSAL;

  if (is_padding || max_seg_per_batch > 1) {
    // Get batch size
    auto b = q_dims[0];
    auto seq_q_tensor =
        graph.tensor(Tensor_attributes()
                         .set_name("seq_q")
                         .set_dim({b, 1, 1, 1})
                         .set_stride({1, 1, 1, 1})
                         .set_uid(next_uid())
                         .set_data_type(cudnn_frontend::DataType_t::INT32));
    auto seq_kv_tensor =
        graph.tensor(Tensor_attributes()
                         .set_name("seq_kv")
                         .set_dim({b, 1, 1, 1})
                         .set_stride({1, 1, 1, 1})
                         .set_uid(next_uid())
                         .set_data_type(cudnn_frontend::DataType_t::INT32));
    sdpa_backward_options.set_padding_mask(true);
    sdpa_backward_options.set_seq_len_q(seq_q_tensor);
    sdpa_backward_options.set_seq_len_kv(seq_kv_tensor);
  }

  std::shared_ptr<Tensor_attributes> offset_q, offset_kv;
  if (max_seg_per_batch > 1) {
    // Get batch size
    auto b = q_dims[0];
    offset_q =
        graph.tensor(Tensor_attributes()
                         .set_name("offset_q")
                         .set_dim({b + 1, 1, 1, 1})
                         .set_stride({1, 1, 1, 1})
                         .set_uid(next_uid())
                         .set_data_type(cudnn_frontend::DataType_t::INT32));
    offset_kv =
        graph.tensor(Tensor_attributes()
                         .set_name("offset_k")
                         .set_dim({b + 1, 1, 1, 1})
                         .set_stride({1, 1, 1, 1})
                         .set_uid(next_uid())
                         .set_data_type(cudnn_frontend::DataType_t::INT32));
    q->set_ragged_offset(offset_q);
    k->set_ragged_offset(offset_kv);
    v->set_ragged_offset(offset_kv);
    o->set_ragged_offset(offset_q);
    dO->set_ragged_offset(offset_q);
  }
  // Setting seed and offset
  std::shared_ptr<Tensor_attributes> seed_tensor;
  std::shared_ptr<Tensor_attributes> offset_tensor;
  if (use_dropout) {
    DCHECK(dropout_rate.has_value());
    // Skip setting UIDs: pass by value tensors go at the end.
    seed_tensor =
        graph.tensor(Tensor_attributes()
                         .set_name("seed")
                         .set_dim({1, 1, 1, 1})
                         .set_stride({1, 1, 1, 1})
                         .set_data_type(cudnn_frontend::DataType_t::INT64)
                         .set_is_pass_by_value(true));
    offset_tensor =
        graph.tensor(Tensor_attributes()
                         .set_name("offset")
                         .set_dim({1, 1, 1, 1})
                         .set_stride({1, 1, 1, 1})
                         .set_data_type(cudnn_frontend::DataType_t::INT64)
                         .set_is_pass_by_value(true));
    sdpa_backward_options.set_dropout((float)dropout_rate.value(), seed_tensor,
                                      offset_tensor);
  }

  if (force_deterministic) {
    sdpa_backward_options.set_deterministic_algorithm(true);
  }

  if (sliding_window_length > 0) {
    sdpa_backward_options.set_sliding_window_length(sliding_window_length);
  }

  if (max_seg_per_batch > 1) {
    sdpa_backward_options.set_max_total_seq_len_q(max_total_seq_len_q);
    sdpa_backward_options.set_max_total_seq_len_kv(max_total_seq_len_kv);
  }

  if (score_mod) {
    ABSL_RETURN_IF_ERROR(score_mod->UpdateCudnnMap(graph, next_uid));
    sdpa_backward_options.set_score_mod(
        [=](Graph graph, Tensor score) -> Tensor {
          return score_mod->Forward(graph, score);
        });
    sdpa_backward_options.set_score_mod_bprop(
        [=](Graph graph, Tensor grad) -> Tensor {
          return score_mod->Backward(graph, grad);
        });
  }
  auto [dQ, dK, dV] =
      graph.sdpa_backward(q, k, v, o, dO, stats, sdpa_backward_options);

  if (max_seg_per_batch > 1) {
    dQ->set_ragged_offset(offset_q);
    dK->set_ragged_offset(offset_kv);
    dV->set_ragged_offset(offset_kv);
  }
  dQ->set_output(true)
      .set_dim(dq_dims)
      .set_stride(dq_desc.GetLogicalStrides())
      .set_uid(next_uid())
      .set_name("dQ")
      .set_data_type(ioDataType);
  dK->set_output(true)
      .set_dim(dk_dims)
      .set_stride(dk_desc.GetLogicalStrides())
      .set_uid(next_uid())
      .set_name("dK")
      .set_data_type(ioDataType);
  dV->set_output(true)
      .set_dim(dv_dims)
      .set_stride(dv_desc.GetLogicalStrides())
      .set_uid(next_uid())
      .set_name("dV")
      .set_data_type(ioDataType);
  if (d_bias_tensor != nullptr) {
    d_bias_tensor->set_uid(next_uid());
  }
  if (seed_tensor != nullptr) {
    seed_tensor->set_uid(next_uid());
  }
  if (offset_tensor != nullptr) {
    offset_tensor->set_uid(next_uid());
  }

  CudnnGraph cudnnGraph(std::move(graph));
  ABSL_RETURN_IF_ERROR(
      cudnnGraph.Prepare(dnn_support, gpu_device_info,
                         EngineOptions{force_deterministic,
                                       /*allow_tf32=*/true,
                                       /*require_command_buffer=*/false}));
  ABSL_RETURN_IF_ERROR(
      cudnnGraph.Build(dnn_support, gpu_device_info, /*plan_id=*/std::nullopt));

  VLOG(4) << "\b flash attention operation backward graph: "
          << cudnnGraph.Graph();

  return cudnnGraph;
#else
  return absl::UnimplementedError(
      "Cudnn flash attention only supported with Cudnn >= 9.0.0");
#endif
}

}  // namespace

absl::StatusOr<CudnnGraph> GetCudnnFlashAttentionOperationGraph(
    dnn::DnnSupport* dnn_support, const DeviceDescription& gpu_device_info,
    const dnn::MatmulTensorDescriptor& q_descriptor,
    const dnn::MatmulTensorDescriptor& k_descriptor,
    const dnn::MatmulTensorDescriptor& v_descriptor,
    const dnn::TensorDescriptor& o_descriptor,
    const std::optional<dnn::TensorDescriptor> bias_descriptor,
    const std::optional<dnn::TensorDescriptor> stats_descriptor,
    const std::optional<dnn::TensorDescriptor> page_table_k_descriptor,
    const std::optional<dnn::TensorDescriptor> page_table_v_descriptor,
    double scale, const bool use_dropout,
    const std::optional<double> dropout_rate, const dnn::FMHAMaskKind mask_type,
    const int sliding_window_length, const int max_seg_per_batch,
    ScoreModFunc* score_mod) {
  std::optional<CudnnGraph> graph;
  ABSL_RETURN_IF_ERROR(WithCudnnFrontend([&]() -> absl::Status {
    absl::StatusOr<CudnnGraph> built = BuildFlashAttentionOperationGraph(
        dnn_support, gpu_device_info, q_descriptor, k_descriptor, v_descriptor,
        o_descriptor, bias_descriptor, stats_descriptor,
        page_table_k_descriptor, page_table_v_descriptor, scale, use_dropout,
        dropout_rate, mask_type, sliding_window_length, max_seg_per_batch,
        score_mod);
    ABSL_RETURN_IF_ERROR(built.status());
    graph.emplace(std::move(*built));
    return absl::OkStatus();
  }));
  return std::move(*graph);
}

absl::StatusOr<CudnnGraph> GetCudnnFlashAttentionBackwardOperationGraph(
    dnn::DnnSupport* dnn_support, const DeviceDescription& gpu_device_info,
    const dnn::MatmulTensorDescriptor& q_desc,
    const dnn::MatmulTensorDescriptor& k_desc,
    const dnn::MatmulTensorDescriptor& p_desc,
    const dnn::MatmulTensorDescriptor& v_desc,
    const dnn::MatmulTensorDescriptor& do_desc,
    const dnn::TensorDescriptor& dq_desc, const dnn::TensorDescriptor& dk_desc,
    const dnn::TensorDescriptor& dv_desc,
    const std::optional<dnn::TensorDescriptor> bias_descriptor,
    const std::optional<dnn::TensorDescriptor> dbias_descriptor,
    std::optional<double> dropout_rate, std::optional<int64_t> seed,
    double scale, bool use_dropout, bool use_bias, dnn::FMHAMaskKind mask_type,
    bool force_deterministic, const int sliding_window_length,
    const int max_seg_per_batch, ScoreModFunc* score_mod) {
  std::optional<CudnnGraph> graph;
  ABSL_RETURN_IF_ERROR(WithCudnnFrontend([&]() -> absl::Status {
    absl::StatusOr<CudnnGraph> built =
        BuildFlashAttentionBackwardOperationGraph(
            dnn_support, gpu_device_info, q_desc, k_desc, p_desc, v_desc,
            do_desc, dq_desc, dk_desc, dv_desc, bias_descriptor,
            dbias_descriptor, dropout_rate, seed, scale, use_dropout, use_bias,
            mask_type, force_deterministic, sliding_window_length,
            max_seg_per_batch, score_mod);
    ABSL_RETURN_IF_ERROR(built.status());
    graph.emplace(std::move(*built));
    return absl::OkStatus();
  }));
  return std::move(*graph);
}

}  // namespace gpu
}  // namespace stream_executor
