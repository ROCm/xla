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

#include "xla/backends/gpu/hlo/transforms/hipdnn_custom_call_compiler.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/dfs_hlo_visitor_with_default.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/service/gpu/stream_executor_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/rocm/hipdnn_graph_spec.pb.h"
#include "xla/stream_executor/rocm/rocm_hipdnn.h"
#include "xla/tsl/protobuf/dnn.pb.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

using se::dnn::DataType;
using se::dnn::MatmulTensorDescriptor;
using se::dnn::TensorDescriptor;
using se::gpu::HipDnnGraphSpec;
using se::gpu::HipDnnSdpaSpec;
using se::gpu::HipDnnTensorSpec;

enum Side { LHS, RHS };

absl::StatusOr<TensorDescriptor> TensorDescriptorFor(const Shape& shape) {
  ABSL_ASSIGN_OR_RETURN(const DataType type,
                        GetDNNDataTypeFromPrimitiveType(shape.element_type()));
  return TensorDescriptor::For(type, shape.dimensions(),
                               shape.layout().minor_to_major());
}

absl::StatusOr<MatmulTensorDescriptor> MatmulTensorDescriptorFor(
    const Shape& shape, const DotDimensionNumbers& dnums, const Side side) {
  ABSL_ASSIGN_OR_RETURN(const DataType type,
                        GetDNNDataTypeFromPrimitiveType(shape.element_type()));
  return MatmulTensorDescriptor::For(
      type, shape.dimensions(), shape.layout().minor_to_major(),
      (side == LHS) ? dnums.lhs_batch_dimensions()
                    : dnums.rhs_batch_dimensions(),
      (side == LHS) ? dnums.lhs_contracting_dimensions()
                    : dnums.rhs_contracting_dimensions());
}

// Collects the tensors of an attention graph. hipDNN, like cuDNN, takes the
// tensors of attention as [batch, heads, sequence, head dim] whatever their
// layout in memory, which the strides describe.
class SdpaSpecBuilder {
 public:
  // `max_seg_per_batch` is the number of sequences packed into one batch
  // entry: batch dimensions are multiplied by it.
  SdpaSpecBuilder(HipDnnGraphSpec& spec, int max_seg_per_batch)
      : spec_(spec), max_seg_per_batch_(max_seg_per_batch) {}

  int AddOperand(absl::string_view name, DataType type,
                 std::vector<int64_t> dims, const std::vector<int64_t>& strides,
                 int operand_index, bool scale_batch = true) {
    if (scale_batch && max_seg_per_batch_ > 1) {
      dims[0] *= max_seg_per_batch_;
    }
    HipDnnTensorSpec* tensor = spec_.add_tensors();
    tensor->set_kind(HipDnnTensorSpec::OPERAND);
    tensor->set_name(name);
    tensor->set_data_type(type);
    tensor->mutable_dims()->Add(dims.begin(), dims.end());
    tensor->mutable_strides()->Add(strides.begin(), strides.end());
    tensor->set_operand_index(operand_index);
    return spec_.tensors_size() - 1;
  }

  // A [length, 1, 1, 1] vector of 32-bit integers: sequence lengths and the
  // offsets of packed sequences.
  int AddInt32Vector(absl::string_view name, int64_t length,
                     int operand_index) {
    return AddOperand(name, DataType::kInt32, {length, 1, 1, 1}, {1, 1, 1, 1},
                      operand_index, /*scale_batch=*/false);
  }

  int AddHostScalar(absl::string_view name,
                    HipDnnTensorSpec::HostScalar host_scalar) {
    HipDnnTensorSpec* tensor = spec_.add_tensors();
    tensor->set_kind(HipDnnTensorSpec::HOST_SCALAR);
    tensor->set_name(name);
    tensor->set_data_type(DataType::kInt64);
    for (int i = 0; i < 4; ++i) {
      tensor->add_dims(1);
      tensor->add_strides(1);
    }
    tensor->set_host_scalar(host_scalar);
    return spec_.tensors_size() - 1;
  }

  void SetRaggedOffset(int tensor, int offsets) {
    spec_.mutable_tensors(tensor)->set_ragged_offset(offsets);
  }

 private:
  HipDnnGraphSpec& spec_;
  const int max_seg_per_batch_;
};

// What the forward and the backward call share: the checks for what hipDNN has
// no graph for and the options of the node.
absl::Status ConfigureSdpa(const HloCustomCallInstruction& custom_call,
                           const CudnnfMHABackendConfig& config,
                           HipDnnSdpaSpec* sdpa) {
  if (config.is_paged_attention()) {
    return Unimplemented(
        "hipDNN has no engine for paged attention (%s). Use the dense key and "
        "value layout on ROCm.",
        custom_call.name());
  }
  if (!custom_call.called_computations().empty()) {
    return Unimplemented(
        "hipDNN has no engine for attention with a score modifier (%s).",
        custom_call.name());
  }
  switch (config.mask_type()) {
    case CudnnfMHABackendConfig::NO_MASK:
      break;
    case CudnnfMHABackendConfig::PADDING:
      sdpa->set_padding_mask(true);
      break;
    case CudnnfMHABackendConfig::CAUSAL:
      sdpa->set_causal_mask(true);
      break;
    case CudnnfMHABackendConfig::PADDING_CAUSAL:
      sdpa->set_padding_mask(true);
      sdpa->set_causal_mask(true);
      break;
    default:
      return Unimplemented(
          "hipDNN has no engine for attention with an ALiBi mask (%s).",
          custom_call.name());
  }
  // Packed sequences are told apart by their lengths as well.
  if (config.max_seg_per_batch() > 1) {
    sdpa->set_padding_mask(true);
  }
  sdpa->set_scale(static_cast<float>(config.fmha_scale()));
  sdpa->set_sliding_window_length(config.sliding_window_length());
  if (config.dropout_rate() > 0) {
    sdpa->set_dropout_probability(static_cast<float>(config.dropout_rate()));
  }
  return absl::OkStatus();
}

absl::StatusOr<HipDnnGraphSpec> ForwardFmhaSpec(
    const HloCustomCallInstruction& custom_call) {
  ABSL_ASSIGN_OR_RETURN(const CudnnfMHAKind kind,
                        GetCudnnfMHAKind(&custom_call));
  ABSL_ASSIGN_OR_RETURN(const GpuBackendConfig gpu_config,
                        custom_call.backend_config<GpuBackendConfig>());
  const CudnnfMHABackendConfig& config = gpu_config.cudnn_fmha_backend_config();

  HipDnnGraphSpec spec;
  spec.set_name("sdpa_fwd");
  HipDnnSdpaSpec* sdpa = spec.add_nodes()->mutable_sdpa();
  spec.mutable_nodes(0)->set_name("sdpa");
  ABSL_RETURN_IF_ERROR(ConfigureSdpa(custom_call, config, sdpa));
  const int max_seg_per_batch = config.max_seg_per_batch();
  SdpaSpecBuilder builder(spec, max_seg_per_batch);

  ABSL_ASSIGN_OR_RETURN(
      const MatmulTensorDescriptor q,
      MatmulTensorDescriptorFor(custom_call.operand(0)->shape(),
                                config.bmm1_dot_dimension_numbers(), LHS));
  ABSL_ASSIGN_OR_RETURN(
      const MatmulTensorDescriptor k,
      MatmulTensorDescriptorFor(custom_call.operand(1)->shape(),
                                config.bmm1_dot_dimension_numbers(), RHS));
  ABSL_ASSIGN_OR_RETURN(
      const MatmulTensorDescriptor v,
      MatmulTensorDescriptorFor(custom_call.operand(2)->shape(),
                                config.bmm2_dot_dimension_numbers(), RHS));
  if (q.type() != k.type() || k.type() != v.type()) {
    return InvalidArgument(
        "The query, key and value of %s do not have one type.",
        custom_call.name());
  }
  spec.set_io_data_type(q.type());
  const int q_tensor =
      builder.AddOperand("q", q.type(), q.GetCudnnCompatibleDimensions(true),
                         q.GetCudnnCompatibleStrides(true), 0);
  const int k_tensor =
      builder.AddOperand("k", k.type(), k.GetCudnnCompatibleDimensions(true),
                         k.GetCudnnCompatibleStrides(true), 1);
  const int v_tensor =
      builder.AddOperand("v", v.type(), v.GetCudnnCompatibleDimensions(false),
                         v.GetCudnnCompatibleStrides(false), 2);
  sdpa->set_q(q_tensor);
  sdpa->set_k(k_tensor);
  sdpa->set_v(v_tensor);
  const int64_t batch = spec.tensors(q_tensor).dims(0);

  int input_index = 3;
  if (kind == CudnnfMHAKind::kScaleBiasSoftmax ||
      kind == CudnnfMHAKind::kScaleBiasSoftmaxDropout) {
    ABSL_ASSIGN_OR_RETURN(
        const TensorDescriptor bias,
        TensorDescriptorFor(custom_call.operand(input_index)->shape()));
    sdpa->set_bias(builder.AddOperand("bias", bias.type(), bias.dimensions(),
                                      bias.GetLogicalStrides(), input_index,
                                      /*scale_batch=*/false));
    ++input_index;
  }
  if (sdpa->padding_mask()) {
    sdpa->set_seq_len_q(
        builder.AddInt32Vector("seq_len_q", batch, input_index));
    sdpa->set_seq_len_kv(
        builder.AddInt32Vector("seq_len_kv", batch, input_index + 1));
    input_index += 2;
  }
  std::optional<int> offsets_q;
  if (max_seg_per_batch > 1) {
    offsets_q = builder.AddInt32Vector("offsets_q", batch + 1, input_index);
    const int offsets_kv =
        builder.AddInt32Vector("offsets_kv", batch + 1, input_index + 1);
    builder.SetRaggedOffset(q_tensor, *offsets_q);
    builder.SetRaggedOffset(k_tensor, offsets_kv);
    builder.SetRaggedOffset(v_tensor, offsets_kv);
    input_index += 2;
  }
  TF_RET_CHECK(input_index == custom_call.operand_count())
      << custom_call.ToString();
  if (sdpa->dropout_probability() > 0) {
    sdpa->set_dropout_seed(
        builder.AddHostScalar("dropout_seed", HipDnnTensorSpec::DROPOUT_SEED));
    sdpa->set_dropout_offset(builder.AddHostScalar(
        "dropout_offset", HipDnnTensorSpec::DROPOUT_OFFSET));
  }

  // The results: the output, the softmax statistics when the call is traced
  // for its gradient, and the workspace.
  const int result_count = ShapeUtil::TupleElementCount(custom_call.shape());
  TF_RET_CHECK(result_count == 2 || result_count == 3)
      << custom_call.ToString();
  ABSL_ASSIGN_OR_RETURN(
      const TensorDescriptor output,
      TensorDescriptorFor(ShapeUtil::GetSubshape(custom_call.shape(), {0})));
  if (output.type() != q.type()) {
    return InvalidArgument(
        "The output of %s does not have the type of its operands.",
        custom_call.name());
  }
  const int o_tensor =
      builder.AddOperand("o", output.type(), output.dimensions(),
                         output.GetLogicalStrides(), input_index);
  if (offsets_q.has_value()) {
    builder.SetRaggedOffset(o_tensor, *offsets_q);
  }
  sdpa->set_result_o(o_tensor);
  if (result_count == 3) {
    ABSL_ASSIGN_OR_RETURN(
        const TensorDescriptor stats,
        TensorDescriptorFor(ShapeUtil::GetSubshape(custom_call.shape(), {1})));
    // The statistics are [batch, heads, sequence] in XLA and
    // [batch, heads, sequence, 1] in the graph.
    std::vector<int64_t> dims = stats.dimensions();
    std::vector<int64_t> strides = stats.GetLogicalStrides();
    dims.push_back(1);
    strides.push_back(1);
    sdpa->set_result_stats(builder.AddOperand("stats", stats.type(), dims,
                                              strides, input_index + 1,
                                              /*scale_batch=*/false));
  }
  return spec;
}

absl::StatusOr<HipDnnGraphSpec> BackwardFmhaSpec(
    const HloCustomCallInstruction& custom_call) {
  ABSL_ASSIGN_OR_RETURN(const CudnnfMHAKind kind,
                        GetCudnnfMHAKind(&custom_call));
  ABSL_ASSIGN_OR_RETURN(const GpuBackendConfig gpu_config,
                        custom_call.backend_config<GpuBackendConfig>());
  const CudnnfMHABackendConfig& config = gpu_config.cudnn_fmha_backend_config();

  HipDnnGraphSpec spec;
  spec.set_name("sdpa_bwd");
  HipDnnSdpaSpec* sdpa = spec.add_nodes()->mutable_sdpa();
  spec.mutable_nodes(0)->set_name("sdpa_backward");
  sdpa->set_backward(true);
  ABSL_RETURN_IF_ERROR(ConfigureSdpa(custom_call, config, sdpa));
  const int max_seg_per_batch = config.max_seg_per_batch();
  SdpaSpecBuilder builder(spec, max_seg_per_batch);

  // The operands: Q, K, V, the softmax statistics of the forward call, dO, the
  // bias, the output of the forward call, then the lengths and the offsets.
  ABSL_ASSIGN_OR_RETURN(
      const MatmulTensorDescriptor q,
      MatmulTensorDescriptorFor(custom_call.operand(0)->shape(),
                                config.bmm1_grad_gemm1_dot_dimension_numbers(),
                                RHS));
  ABSL_ASSIGN_OR_RETURN(
      const MatmulTensorDescriptor k,
      MatmulTensorDescriptorFor(custom_call.operand(1)->shape(),
                                config.bmm1_grad_gemm2_dot_dimension_numbers(),
                                RHS));
  ABSL_ASSIGN_OR_RETURN(
      const MatmulTensorDescriptor v,
      MatmulTensorDescriptorFor(custom_call.operand(2)->shape(),
                                config.bmm2_grad_gemm2_dot_dimension_numbers(),
                                RHS));
  // The attention probabilities are never materialized; their shape gives the
  // layout of the statistics.
  ABSL_ASSIGN_OR_RETURN(const Shape p_shape,
                        Shape::FromProto(config.intermediate_tensor_shape()));
  ABSL_ASSIGN_OR_RETURN(
      const MatmulTensorDescriptor p,
      MatmulTensorDescriptorFor(
          p_shape, config.bmm2_grad_gemm1_dot_dimension_numbers(), LHS));
  ABSL_ASSIGN_OR_RETURN(
      const MatmulTensorDescriptor d_output,
      MatmulTensorDescriptorFor(custom_call.operand(4)->shape(),
                                config.bmm2_grad_gemm1_dot_dimension_numbers(),
                                RHS));
  if (q.type() != k.type() || k.type() != v.type() ||
      v.type() != d_output.type()) {
    return InvalidArgument("The operands of %s do not have one type.",
                           custom_call.name());
  }
  spec.set_io_data_type(q.type());

  const std::vector<int64_t> q_dims = q.GetCudnnCompatibleDimensions(false);
  const std::vector<int64_t> k_dims = k.GetCudnnCompatibleDimensions(false);
  const int q_tensor = builder.AddOperand(
      "q", q.type(), q_dims, q.GetCudnnCompatibleStrides(false), 0);
  const int k_tensor = builder.AddOperand(
      "k", k.type(), k_dims, k.GetCudnnCompatibleStrides(false), 1);
  const int v_tensor =
      builder.AddOperand("v", v.type(), v.GetCudnnCompatibleDimensions(true),
                         v.GetCudnnCompatibleStrides(true), 2);
  sdpa->set_q(q_tensor);
  sdpa->set_k(k_tensor);
  sdpa->set_v(v_tensor);
  const int64_t batch = spec.tensors(q_tensor).dims(0);

  const std::vector<int64_t> p_dims = p.GetCudnnCompatibleDimensions(false);
  const std::vector<int64_t> p_strides = p.GetCudnnCompatibleStrides(false);
  TF_RET_CHECK(p_dims.size() == 4) << custom_call.ToString();
  std::vector<int64_t> stats_dims(p_dims.begin(), p_dims.end() - 1);
  stats_dims.push_back(1);
  std::vector<int64_t> stats_strides;
  for (const int64_t stride : p_strides) {
    stats_strides.push_back(stride / p_dims.back());
  }
  stats_strides[3] = 1;
  sdpa->set_stats(builder.AddOperand("stats", DataType::kFloat, stats_dims,
                                     stats_strides, 3));

  const std::vector<int64_t> do_dims =
      d_output.GetCudnnCompatibleDimensions(false);
  const std::vector<int64_t> do_strides =
      d_output.GetCudnnCompatibleStrides(false);
  const int do_tensor =
      builder.AddOperand("d_o", d_output.type(), do_dims, do_strides, 4);
  sdpa->set_d_o(do_tensor);

  int input_index = 5;
  const bool has_bias = kind == CudnnfMHAKind::kBackwardScaleBiasSoftmax ||
                        kind == CudnnfMHAKind::kBackwardScaleBiasSoftmaxDropout;
  if (has_bias) {
    ABSL_ASSIGN_OR_RETURN(
        const TensorDescriptor bias,
        TensorDescriptorFor(custom_call.operand(input_index)->shape()));
    sdpa->set_bias(builder.AddOperand("bias", bias.type(), bias.dimensions(),
                                      bias.GetLogicalStrides(), input_index,
                                      /*scale_batch=*/false));
    ++input_index;
  }
  // The output of the forward call has the shape and the layout of dO.
  const int o_tensor = builder.AddOperand("o", d_output.type(), do_dims,
                                          do_strides, input_index);
  sdpa->set_o(o_tensor);
  ++input_index;
  if (sdpa->padding_mask()) {
    sdpa->set_seq_len_q(
        builder.AddInt32Vector("seq_len_q", batch, input_index));
    sdpa->set_seq_len_kv(
        builder.AddInt32Vector("seq_len_kv", batch, input_index + 1));
    input_index += 2;
  }
  std::optional<int> offsets_q;
  std::optional<int> offsets_kv;
  if (max_seg_per_batch > 1) {
    offsets_q = builder.AddInt32Vector("offsets_q", batch + 1, input_index);
    offsets_kv =
        builder.AddInt32Vector("offsets_kv", batch + 1, input_index + 1);
    builder.SetRaggedOffset(q_tensor, *offsets_q);
    builder.SetRaggedOffset(k_tensor, *offsets_kv);
    builder.SetRaggedOffset(v_tensor, *offsets_kv);
    builder.SetRaggedOffset(o_tensor, *offsets_q);
    builder.SetRaggedOffset(do_tensor, *offsets_q);
    input_index += 2;
    // Every batch entry holds at most one sequence length of tokens, however
    // many sequences are packed into it.
    sdpa->set_max_total_seq_len_q(q_dims[0] * q_dims[2]);
    sdpa->set_max_total_seq_len_kv(k_dims[0] * k_dims[2]);
  }
  TF_RET_CHECK(input_index == custom_call.operand_count())
      << custom_call.ToString();
  if (sdpa->dropout_probability() > 0) {
    sdpa->set_dropout_seed(
        builder.AddHostScalar("dropout_seed", HipDnnTensorSpec::DROPOUT_SEED));
    sdpa->set_dropout_offset(builder.AddHostScalar(
        "dropout_offset", HipDnnTensorSpec::DROPOUT_OFFSET));
  }

  // The results: dQ, dK, dV, the gradient of the bias if it is wanted, and the
  // workspace.
  const int result_count = ShapeUtil::TupleElementCount(custom_call.shape());
  TF_RET_CHECK(result_count == 4 || result_count == 5)
      << custom_call.ToString();
  auto add_gradient = [&](absl::string_view name, int tuple_index,
                          std::optional<int> offsets) -> absl::StatusOr<int> {
    ABSL_ASSIGN_OR_RETURN(const TensorDescriptor gradient,
                          TensorDescriptorFor(ShapeUtil::GetSubshape(
                              custom_call.shape(), {tuple_index})));
    const int tensor = builder.AddOperand(
        name, gradient.type(), gradient.dimensions(),
        gradient.GetLogicalStrides(), input_index + tuple_index);
    if (offsets.has_value()) {
      builder.SetRaggedOffset(tensor, *offsets);
    }
    return tensor;
  };
  ABSL_ASSIGN_OR_RETURN(const int dq_tensor, add_gradient("d_q", 0, offsets_q));
  ABSL_ASSIGN_OR_RETURN(const int dk_tensor,
                        add_gradient("d_k", 1, offsets_kv));
  ABSL_ASSIGN_OR_RETURN(const int dv_tensor,
                        add_gradient("d_v", 2, offsets_kv));
  sdpa->set_result_dq(dq_tensor);
  sdpa->set_result_dk(dk_tensor);
  sdpa->set_result_dv(dv_tensor);
  if (result_count == 5) {
    if (!has_bias) {
      return InvalidArgument(
          "%s computes the gradient of a bias it does not "
          "have.",
          custom_call.name());
    }
    ABSL_ASSIGN_OR_RETURN(
        const TensorDescriptor dbias,
        TensorDescriptorFor(ShapeUtil::GetSubshape(custom_call.shape(), {3})));
    sdpa->set_result_dbias(
        builder.AddOperand("d_bias", dbias.type(), dbias.dimensions(),
                           dbias.GetLogicalStrides(), input_index + 3,
                           /*scale_batch=*/false));
  }
  return spec;
}

class HipDnnCustomCallVisitor : public DfsHloRewriteVisitor {
 public:
  HipDnnCustomCallVisitor(const absl::StatusOr<se::gpu::HipDnn*>& hipdnn,
                          BinaryMap& compilation_results, bool measure,
                          const se::gpu::HipDnnMeasurementCache& cache)
      : hipdnn_(hipdnn),
        compilation_results_(compilation_results),
        measure_(measure),
        cache_(cache) {}

  absl::Status HandleCustomCall(HloInstruction* hlo) override {
    if (!IsCustomCallTofMHA(*hlo) && !IsCustomCallTofMHAF8(*hlo)) {
      return absl::OkStatus();
    }
    ABSL_ASSIGN_OR_RETURN(const std::string fingerprint_without_workspace,
                          FingerprintWithBackendConfig<GpuBackendConfig>(*hlo));
    auto workspace_size_it =
        workspace_sizes_.find(fingerprint_without_workspace);
    if (workspace_size_it != workspace_sizes_.end()) {
      SetWorkspaceSize(*hlo, workspace_size_it->second);
      MarkAsChanged();
      return absl::OkStatus();
    }

    ABSL_ASSIGN_OR_RETURN(
        const std::string serialized,
        Compile(*Cast<HloCustomCallInstruction>(hlo)),
        _ << "\nFused attention (" << hlo->custom_call_target()
          << ") runs through hipDNN on ROCm and has no other implementation "
             "there: "
          << hlo->ToString());
    ABSL_ASSIGN_OR_RETURN(const se::gpu::HipDnnCompiledGraph envelope,
                          se::gpu::ParseHipDnnCompiledGraph(serialized));
    workspace_sizes_.emplace(fingerprint_without_workspace,
                             envelope.workspace_size());
    SetWorkspaceSize(*hlo, envelope.workspace_size());
    // The emitter looks the graph up by the fingerprint of the call with its
    // workspace.
    ABSL_ASSIGN_OR_RETURN(const std::string fingerprint_with_workspace,
                          FingerprintWithBackendConfig<GpuBackendConfig>(*hlo));
    compilation_results_[fingerprint_with_workspace] = serialized;
    MarkAsChanged();
    return absl::OkStatus();
  }

 private:
  absl::StatusOr<std::string> Compile(
      const HloCustomCallInstruction& custom_call) {
    if (!hipdnn_.ok()) {
      return hipdnn_.status();
    }
    ABSL_ASSIGN_OR_RETURN(const HipDnnGraphSpec spec,
                          HipDnnFmhaSpec(custom_call));
    se::gpu::HipDnnPlanRequest request;
    request.require_determinism =
        RequireDeterminism(custom_call.GetModule()->config());
    request.measure = measure_;
    request.cache = cache_;
    absl::StatusOr<std::string> serialized = (*hipdnn_)->Compile(spec, request);
    if (!absl::IsUnimplemented(serialized.status())) {
      return serialized;
    }
    // No engine takes the graph. Name the likely reason where there is one.
    std::string message(serialized.status().message());
    if (request.require_determinism) {
      absl::StrAppend(
          &message,
          " The module asks for deterministic operations "
          "(--xla_gpu_deterministic_ops or "
          "--xla_gpu_exclude_nondeterministic_ops), and hipDNN has no "
          "attention engine that guarantees bit-reproducible results for "
          "this call.");
    }
    if (spec.nodes(0).sdpa().has_max_total_seq_len_q() ||
        spec.tensors(spec.nodes(0).sdpa().q()).has_ragged_offset()) {
      absl::StrAppend(&message,
                      " The call packs several sequences into a batch entry, "
                      "and hipDNN's attention engines do not take packed "
                      "sequences in this form.");
    }
    return absl::UnimplementedError(message);
  }

  // The workspace is the last result of the call.
  static void SetWorkspaceSize(HloInstruction& hlo, int64_t workspace_size) {
    if (workspace_size == 0) {
      return;
    }
    VLOG(4) << "Applying workspace size " << workspace_size << " to "
            << hlo.ToString();
    hlo.mutable_shape()->mutable_tuple_shapes()->back().set_dimensions(
        0, workspace_size);
  }

  const absl::StatusOr<se::gpu::HipDnn*>& hipdnn_;
  // <fingerprint of the custom call, serialized HipDnnCompiledGraph>.
  BinaryMap& compilation_results_;
  const bool measure_;
  const se::gpu::HipDnnMeasurementCache& cache_;
  // Fingerprint of a call before it has a workspace -> the workspace its plan
  // needs.
  absl::flat_hash_map<std::string, int64_t> workspace_sizes_;
};

}  // namespace

absl::StatusOr<HipDnnGraphSpec> HipDnnFmhaSpec(
    const HloCustomCallInstruction& custom_call) {
  if (IsCustomCallTofMHAF8(custom_call)) {
    return Unimplemented(
        "hipDNN has no engine for FP8 attention (%s). Use f16 or bf16 "
        "operands on ROCm.",
        custom_call.name());
  }
  if (IsFwdCustomCallTofMHA(custom_call)) {
    return ForwardFmhaSpec(custom_call);
  }
  if (IsBwdCustomCallTofMHA(custom_call)) {
    return BackwardFmhaSpec(custom_call);
  }
  return InvalidArgument("%s is not a fused attention custom call.",
                         custom_call.name());
}

absl::StatusOr<bool> HipDnnCustomCallCompiler::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  return HipDnnCustomCallVisitor(hipdnn_, compilation_results_, measure_,
                                 cache_)
      .RunOnModule(module, execution_threads);
}

}  // namespace gpu
}  // namespace xla
