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

// The hipDNN-backed implementation of the HipDnn interface. This is the only
// translation unit in XLA that includes hipDNN headers.
//
// The hipDNN frontend is header-only and is used in its runtime-load mode
// (HIPDNN_FRONTEND_RUNTIME_LOAD_BACKEND): the backend library is resolved with
// dlopen() by the first call that needs it, so XLA neither links against it
// nor loads it unless hipDNN is actually used. The frontend throws and catches
// exceptions internally, which is why this file is built with -fexceptions;
// nothing is allowed to propagate out of it.

#include "xla/stream_executor/rocm/rocm_hipdnn.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <link.h>
#include <sys/auxv.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>  // NOLINT: timing of measurements on the device.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>  // NOLINT: hipDNN's API hands out paths.
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/stream_executor/activate_context.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/rocm/hipdnn_graph_spec.pb.h"
#include "xla/stream_executor/rocm/hipdnn_measurement_cache.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/lib/strings/proto_serialization.h"
#include "xla/tsl/protobuf/dnn.pb.h"

// glibc before 2.28 defines major() and minor() as macros in
// <sys/sysmacros.h>, which <sys/types.h> pulls in, and hipDNN's
// VersionUtils.hpp has members with those names. The system headers hipDNN uses
// are included above so that their include guards are set; the macros can then
// be dropped before hipDNN is parsed.
#undef major
#undef minor

#include <hipdnn_frontend.hpp>
#include <hipdnn_frontend/version.h>

namespace stream_executor {
namespace gpu {
namespace {

namespace fe = hipdnn_frontend;

using TensorPtr = std::shared_ptr<fe::graph::TensorAttributes>;

// The MIOpen provider's knob bounding the workspace its convolution solvers
// may use. Other engines do not have it.
constexpr char kWorkspaceLimitKnob[] = "global.workspace_size_limit";

// How a measurement times a plan or a copy: after a first execution that does
// not count (the MIOpen engines choose their algorithm in it), the fastest of
// at least kMinTimedRuns executions, and of as many more as fit into
// kTimedRunsBudgetMs, up to kMaxTimedRuns. The executions of a graph are a
// small part of what a measurement takes, the first one aside.
constexpr int kMinTimedRuns = 3;
constexpr int kMaxTimedRuns = 8;
constexpr double kTimedRunsBudgetMs = 5.0;

// An engine replaces one that hipDNN's heuristic ranks before it only if it
// is faster by more than this factor: differences below that are noise, and
// the heuristic's order then keeps the choice the same from one compilation
// to the next.
constexpr double kMinSpeedup = 1.03;

absl::Status ToStatus(const fe::Error& error, absl::string_view context) {
  if (error.is_good()) {
    return absl::OkStatus();
  }
  std::string message =
      absl::StrCat("hipDNN: ", context, ": ", error.get_message());
  switch (error.get_code()) {
    // The graph is well formed, but no engine runs it (under the filters in
    // effect). Callers treat this as "use something else".
    case fe::ErrorCode::GRAPH_NOT_SUPPORTED:
    case fe::ErrorCode::GRAPH_EXECUTION_PLAN_CREATION_FAILED:
    case fe::ErrorCode::UNSUPPORTED_GRAPH_FORMAT:
      return absl::UnimplementedError(message);
    case fe::ErrorCode::INVALID_VALUE:
    case fe::ErrorCode::ATTRIBUTE_NOT_SET:
    case fe::ErrorCode::SHAPE_DEDUCTION_FAILED:
    case fe::ErrorCode::INVALID_TENSOR_NAME:
    case fe::ErrorCode::INVALID_VARIANT_PACK:
      return absl::InvalidArgumentError(message);
    default:
      return absl::InternalError(message);
  }
}

// Runs `fn`, which returns an absl::Status or absl::StatusOr, and converts
// anything it throws into an error status.
template <typename Fn>
auto NoThrow(absl::string_view what, Fn&& fn) -> std::invoke_result_t<Fn> {
  try {
    return fn();
  } catch (const std::exception& e) {
    return absl::InternalError(
        absl::StrCat("hipDNN threw while ", what, ": ", e.what()));
  } catch (...) {
    return absl::InternalError(
        absl::StrCat("hipDNN threw an unknown exception while ", what));
  }
}

absl::StatusOr<fe::DataType> ToHipDnnDataType(dnn::DataType type) {
  switch (type) {
    case dnn::DataType::kFloat:
      return fe::DataType::FLOAT;
    case dnn::DataType::kDouble:
      return fe::DataType::DOUBLE;
    case dnn::DataType::kHalf:
      return fe::DataType::HALF;
    case dnn::DataType::kBF16:
      return fe::DataType::BFLOAT16;
    case dnn::DataType::kInt8:
      return fe::DataType::INT8;
    case dnn::DataType::kInt32:
      return fe::DataType::INT32;
    case dnn::DataType::kInt64:
      return fe::DataType::INT64;
    default:
      return absl::UnimplementedError(absl::StrCat(
          "hipDNN graphs do not support data type ", dnn::DataType_Name(type)));
  }
}

std::vector<int64_t> ToVector(
    const google::protobuf::RepeatedField<int64_t>& field) {
  return std::vector<int64_t>(field.begin(), field.end());
}

// A hipDNN graph built from a spec.
struct BuiltGraph {
  // A scalar that hipDNN reads from host memory when the graph executes.
  struct HostScalar {
    int64_t uid;
    HipDnnTensorSpec::HostScalar kind;
    float constant;
  };

  std::string name;
  fe::graph::Graph graph;
  // The number of XLA operands the graph binds: uid i + 1 is operand i.
  int64_t operand_count = 0;
  std::vector<HostScalar> host_scalars;
};

// hipDNN identifies the tensors of a variant pack by uid. Operands get the
// uids cuDNN graphs use in XLA (operand index + 1); every other tensor gets a
// uid after those.
class SpecGraphBuilder {
 public:
  explicit SpecGraphBuilder(const HipDnnGraphSpec& spec) : spec_(spec) {}

  absl::Status Build(BuiltGraph* out) {
    ABSL_RETURN_IF_ERROR(CheckSpec());
    ABSL_ASSIGN_OR_RETURN(const fe::DataType io_type,
                          ToHipDnnDataType(spec_.io_data_type()));
    out->name = spec_.name();
    fe::graph::Graph& graph = out->graph;
    graph.set_name(spec_.name())
        .set_io_data_type(io_type)
        .set_intermediate_data_type(fe::DataType::FLOAT)
        .set_compute_data_type(fe::DataType::FLOAT);

    // Tensors that no node creates are graph inputs.
    tensors_.resize(spec_.tensors_size());
    for (int i = 0; i < spec_.tensors_size(); ++i) {
      if (node_created_[i]) {
        continue;
      }
      fe::graph::TensorAttributes attributes;
      ABSL_RETURN_IF_ERROR(Configure(i, attributes));
      tensors_[i] = fe::graph::Graph::tensor(attributes);
    }
    // Ragged offsets refer to other graph inputs, so they are attached once
    // all of those exist.
    for (int i = 0; i < spec_.tensors_size(); ++i) {
      if (!node_created_[i]) {
        ABSL_RETURN_IF_ERROR(AttachRaggedOffset(i));
      }
    }

    for (const HipDnnNodeSpec& node : spec_.nodes()) {
      switch (node.op_case()) {
        case HipDnnNodeSpec::kConv:
          ABSL_RETURN_IF_ERROR(AddConv(node, graph));
          break;
        case HipDnnNodeSpec::kPointwise:
          ABSL_RETURN_IF_ERROR(AddPointwise(node, graph));
          break;
        case HipDnnNodeSpec::kSdpa:
          ABSL_RETURN_IF_ERROR(AddSdpa(node, graph));
          break;
        case HipDnnNodeSpec::kLayerNorm:
          ABSL_RETURN_IF_ERROR(AddLayerNorm(node, graph));
          break;
        case HipDnnNodeSpec::OP_NOT_SET:
          return absl::InvalidArgumentError(absl::StrCat(
              "hipDNN graph node '", node.name(), "' has no operation."));
      }
    }

    out->operand_count = operand_count_;
    for (int i = 0; i < spec_.tensors_size(); ++i) {
      const HipDnnTensorSpec& tensor = spec_.tensors(i);
      if (tensor.kind() == HipDnnTensorSpec::HOST_SCALAR) {
        out->host_scalars.push_back(
            {Uid(i), tensor.host_scalar(), tensor.constant_f32()});
      }
    }
    return absl::OkStatus();
  }

 private:
  // Validates everything Build() relies on: specs come out of serialized
  // executables.
  absl::Status CheckSpec() {
    const int tensor_count = spec_.tensors_size();
    node_created_.assign(tensor_count, false);
    std::vector<bool> operand_seen;
    for (int i = 0; i < tensor_count; ++i) {
      const HipDnnTensorSpec& tensor = spec_.tensors(i);
      if (tensor.dims_size() != tensor.strides_size()) {
        return absl::InvalidArgumentError(
            absl::StrCat("hipDNN graph tensor '", tensor.name(), "' has ",
                         tensor.dims_size(), " dimensions but ",
                         tensor.strides_size(), " strides."));
      }
      switch (tensor.kind()) {
        case HipDnnTensorSpec::OPERAND: {
          const int index = tensor.operand_index();
          if (index < 0) {
            return absl::InvalidArgumentError(
                absl::StrCat("hipDNN graph tensor '", tensor.name(),
                             "' has a negative operand index."));
          }
          if (index >= operand_seen.size()) {
            operand_seen.resize(index + 1, false);
          }
          if (operand_seen[index]) {
            return absl::InvalidArgumentError(absl::StrCat(
                "hipDNN graph binds operand ", index, " more than once."));
          }
          operand_seen[index] = true;
          break;
        }
        case HipDnnTensorSpec::VIRTUAL:
          break;
        case HipDnnTensorSpec::HOST_SCALAR:
          if (tensor.host_scalar() ==
              HipDnnTensorSpec::HOST_SCALAR_UNSPECIFIED) {
            return absl::InvalidArgumentError(
                absl::StrCat("hipDNN graph tensor '", tensor.name(),
                             "' is a host scalar without a value."));
          }
          break;
        default:
          return absl::InvalidArgumentError(absl::StrCat(
              "hipDNN graph tensor '", tensor.name(), "' has no kind."));
      }
      if (tensor.has_ragged_offset() &&
          (tensor.ragged_offset() < 0 ||
           tensor.ragged_offset() >= tensor_count)) {
        return absl::InvalidArgumentError(absl::StrCat(
            "hipDNN graph tensor '", tensor.name(),
            "' refers to a ragged-offset tensor that does not exist."));
      }
    }
    for (int index = 0; index < operand_seen.size(); ++index) {
      if (!operand_seen[index]) {
        return absl::InvalidArgumentError(
            absl::StrCat("hipDNN graph does not bind operand ", index, "."));
      }
    }
    operand_count_ = operand_seen.size();

    for (const HipDnnNodeSpec& node : spec_.nodes()) {
      std::vector<int> created;
      std::vector<int> used;
      CollectTensors(node, &created, &used);
      for (const int index : used) {
        if (index < 0 || index >= tensor_count) {
          return absl::InvalidArgumentError(absl::StrCat(
              "hipDNN graph node '", node.name(), "' refers to tensor ", index,
              ", which does not exist."));
        }
      }
      for (const int index : created) {
        if (index < 0 || index >= tensor_count) {
          return absl::InvalidArgumentError(absl::StrCat(
              "hipDNN graph node '", node.name(), "' refers to tensor ", index,
              ", which does not exist."));
        }
        if (node_created_[index]) {
          return absl::InvalidArgumentError(
              absl::StrCat("hipDNN graph tensor ", index,
                           " is produced by more than one node."));
        }
        node_created_[index] = true;
      }
    }
    return absl::OkStatus();
  }

  // Lists the tensors whose attribute objects the node's frontend call creates
  // (`created`) and the ones it is handed (`used`).
  static void CollectTensors(const HipDnnNodeSpec& node,
                             std::vector<int>* created,
                             std::vector<int>* used) {
    auto use = [used](bool has, int index) {
      if (has) {
        used->push_back(index);
      }
    };
    auto create = [created](bool has, int index) {
      if (has) {
        created->push_back(index);
      }
    };
    switch (node.op_case()) {
      case HipDnnNodeSpec::kConv:
        use(true, node.conv().lhs());
        use(true, node.conv().rhs());
        create(true, node.conv().result());
        break;
      case HipDnnNodeSpec::kPointwise:
        use(true, node.pointwise().in0());
        use(node.pointwise().has_in1(), node.pointwise().in1());
        create(true, node.pointwise().result());
        break;
      case HipDnnNodeSpec::kSdpa: {
        const HipDnnSdpaSpec& sdpa = node.sdpa();
        use(true, sdpa.q());
        use(true, sdpa.k());
        use(true, sdpa.v());
        use(sdpa.has_bias(), sdpa.bias());
        use(sdpa.has_seq_len_q(), sdpa.seq_len_q());
        use(sdpa.has_seq_len_kv(), sdpa.seq_len_kv());
        use(sdpa.has_dropout_seed(), sdpa.dropout_seed());
        use(sdpa.has_dropout_offset(), sdpa.dropout_offset());
        use(sdpa.has_o(), sdpa.o());
        use(sdpa.has_d_o(), sdpa.d_o());
        use(sdpa.has_stats(), sdpa.stats());
        // The bias gradient is the one output the caller creates.
        use(sdpa.has_result_dbias(), sdpa.result_dbias());
        create(sdpa.has_result_o(), sdpa.result_o());
        create(sdpa.has_result_stats(), sdpa.result_stats());
        create(sdpa.has_result_dq(), sdpa.result_dq());
        create(sdpa.has_result_dk(), sdpa.result_dk());
        create(sdpa.has_result_dv(), sdpa.result_dv());
        break;
      }
      case HipDnnNodeSpec::kLayerNorm: {
        const HipDnnLayerNormSpec& norm = node.layer_norm();
        const bool backward = norm.kind() == HipDnnLayerNormSpec::BWD;
        use(true, norm.x());
        use(true, norm.scale());
        use(norm.has_bias(), norm.bias());
        use(norm.has_epsilon(), norm.epsilon());
        use(norm.has_dy(), norm.dy());
        if (backward) {
          use(norm.has_mean(), norm.mean());
          use(norm.has_inv_variance(), norm.inv_variance());
        } else {
          create(norm.has_mean(), norm.mean());
          create(norm.has_inv_variance(), norm.inv_variance());
        }
        create(true, norm.result());
        create(norm.has_result_dscale(), norm.result_dscale());
        create(norm.has_result_dbias(), norm.result_dbias());
        break;
      }
      case HipDnnNodeSpec::OP_NOT_SET:
        break;
    }
  }

  int64_t Uid(int tensor_index) const {
    const HipDnnTensorSpec& tensor = spec_.tensors(tensor_index);
    if (tensor.kind() == HipDnnTensorSpec::OPERAND) {
      return tensor.operand_index() + 1;
    }
    return operand_count_ + 1 + tensor_index;
  }

  // Applies the spec of tensor `index` to `attributes`.
  absl::Status Configure(int index, fe::graph::TensorAttributes& attributes) {
    const HipDnnTensorSpec& tensor = spec_.tensors(index);
    ABSL_ASSIGN_OR_RETURN(const fe::DataType type,
                          ToHipDnnDataType(tensor.data_type()));
    attributes.set_name(tensor.name())
        .set_dim(ToVector(tensor.dims()))
        .set_stride(ToVector(tensor.strides()))
        .set_data_type(type)
        .set_uid(Uid(index));
    if (tensor.kind() == HipDnnTensorSpec::HOST_SCALAR) {
      attributes.set_is_pass_by_value(true);
    }
    return absl::OkStatus();
  }

  absl::Status AttachRaggedOffset(int index) {
    const HipDnnTensorSpec& tensor = spec_.tensors(index);
    if (!tensor.has_ragged_offset()) {
      return absl::OkStatus();
    }
    const TensorPtr& offsets = tensors_[tensor.ragged_offset()];
    if (offsets == nullptr || tensors_[index] == nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("hipDNN graph tensor '", tensor.name(),
                       "' uses ragged offsets that are not available yet."));
    }
    tensors_[index]->set_ragged_offset(offsets);
    return absl::OkStatus();
  }

  // Takes over the attribute object the frontend created for a node output.
  absl::Status Adopt(int index, TensorPtr created) {
    if (created == nullptr) {
      return absl::InternalError(absl::StrCat(
          "hipDNN did not create tensor '", spec_.tensors(index).name(), "'."));
    }
    ABSL_RETURN_IF_ERROR(Configure(index, *created));
    if (spec_.tensors(index).kind() == HipDnnTensorSpec::OPERAND) {
      created->set_output(true);
    }
    tensors_[index] = std::move(created);
    return AttachRaggedOffset(index);
  }

  absl::StatusOr<TensorPtr> Input(int index) const {
    if (tensors_[index] == nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("hipDNN graph tensor '", spec_.tensors(index).name(),
                       "' is used before the node that produces it."));
    }
    return tensors_[index];
  }

  absl::Status AddConv(const HipDnnNodeSpec& node, fe::graph::Graph& graph) {
    const HipDnnConvSpec& conv = node.conv();
    ABSL_ASSIGN_OR_RETURN(TensorPtr lhs, Input(conv.lhs()));
    ABSL_ASSIGN_OR_RETURN(TensorPtr rhs, Input(conv.rhs()));
    auto configure = [&](auto attributes) {
      attributes.set_name(node.name())
          .set_pre_padding(ToVector(conv.pre_padding()))
          .set_post_padding(ToVector(conv.post_padding()))
          .set_stride(ToVector(conv.stride()))
          .set_dilation(ToVector(conv.dilation()))
          .set_convolution_mode(fe::ConvolutionMode::CROSS_CORRELATION);
      return attributes;
    };
    TensorPtr result;
    switch (conv.kind()) {
      case HipDnnConvSpec::FPROP:
        result = graph.conv_fprop(lhs, rhs,
                                  configure(fe::graph::ConvFpropAttributes()));
        break;
      case HipDnnConvSpec::DGRAD:
        result = graph.conv_dgrad(lhs, rhs,
                                  configure(fe::graph::ConvDgradAttributes()));
        break;
      case HipDnnConvSpec::WGRAD:
        // hipDNN takes the output gradient first; XLA has the input first.
        result = graph.conv_wgrad(rhs, lhs,
                                  configure(fe::graph::ConvWgradAttributes()));
        break;
      default:
        return absl::InvalidArgumentError(absl::StrCat(
            "hipDNN graph convolution '", node.name(), "' has no kind."));
    }
    return Adopt(conv.result(), std::move(result));
  }

  absl::Status AddPointwise(const HipDnnNodeSpec& node,
                            fe::graph::Graph& graph) {
    const HipDnnPointwiseSpec& pointwise = node.pointwise();
    ABSL_ASSIGN_OR_RETURN(TensorPtr in0, Input(pointwise.in0()));
    ABSL_ASSIGN_OR_RETURN(const fe::DataType compute_type,
                          ToHipDnnDataType(pointwise.compute_type()));
    fe::graph::PointwiseAttributes attributes;
    attributes.set_name(node.name()).set_compute_data_type(compute_type);
    TensorPtr result;
    switch (pointwise.mode()) {
      case HipDnnPointwiseSpec::ADD: {
        if (!pointwise.has_in1()) {
          return absl::InvalidArgumentError(absl::StrCat(
              "hipDNN graph node '", node.name(), "' adds a single tensor."));
        }
        ABSL_ASSIGN_OR_RETURN(TensorPtr in1, Input(pointwise.in1()));
        attributes.set_mode(fe::PointwiseMode::ADD);
        result = graph.pointwise(in0, in1, attributes);
        break;
      }
      case HipDnnPointwiseSpec::RELU:
        attributes.set_mode(fe::PointwiseMode::RELU_FWD);
        if (pointwise.has_relu_lower_clip()) {
          attributes.set_relu_lower_clip(pointwise.relu_lower_clip());
        }
        if (pointwise.has_relu_upper_clip()) {
          attributes.set_relu_upper_clip(pointwise.relu_upper_clip());
        }
        result = graph.pointwise(in0, attributes);
        break;
      default:
        return absl::InvalidArgumentError(absl::StrCat(
            "hipDNN graph node '", node.name(), "' has no pointwise mode."));
    }
    return Adopt(pointwise.result(), std::move(result));
  }

  absl::Status AddSdpa(const HipDnnNodeSpec& node, fe::graph::Graph& graph) {
    const HipDnnSdpaSpec& sdpa = node.sdpa();
    ABSL_ASSIGN_OR_RETURN(TensorPtr q, Input(sdpa.q()));
    ABSL_ASSIGN_OR_RETURN(TensorPtr k, Input(sdpa.k()));
    ABSL_ASSIGN_OR_RETURN(TensorPtr v, Input(sdpa.v()));

    // The options forward and backward attention share.
    auto configure = [&](auto& attributes) -> absl::Status {
      attributes.set_name(node.name())
          .set_causal_mask(sdpa.causal_mask())
          .set_attn_scale(sdpa.scale());
      if (sdpa.has_bias()) {
        ABSL_ASSIGN_OR_RETURN(TensorPtr bias, Input(sdpa.bias()));
        attributes.set_bias(bias);
      }
      if (sdpa.padding_mask()) {
        if (!sdpa.has_seq_len_q() || !sdpa.has_seq_len_kv()) {
          return absl::InvalidArgumentError(
              absl::StrCat("hipDNN graph node '", node.name(),
                           "' has a padding mask but no sequence lengths."));
        }
        ABSL_ASSIGN_OR_RETURN(TensorPtr seq_len_q, Input(sdpa.seq_len_q()));
        ABSL_ASSIGN_OR_RETURN(TensorPtr seq_len_kv, Input(sdpa.seq_len_kv()));
        attributes.set_padding_mask(true);
        attributes.set_seq_len_q(seq_len_q);
        attributes.set_seq_len_kv(seq_len_kv);
      }
      if (sdpa.has_dropout_seed() || sdpa.has_dropout_offset()) {
        if (!sdpa.has_dropout_seed() || !sdpa.has_dropout_offset()) {
          return absl::InvalidArgumentError(absl::StrCat(
              "hipDNN graph node '", node.name(),
              "' needs both a dropout seed and a dropout offset."));
        }
        ABSL_ASSIGN_OR_RETURN(TensorPtr seed, Input(sdpa.dropout_seed()));
        ABSL_ASSIGN_OR_RETURN(TensorPtr offset, Input(sdpa.dropout_offset()));
        attributes.set_dropout(sdpa.dropout_probability(), seed, offset);
      }
      if (sdpa.sliding_window_length() > 0) {
        attributes.set_sliding_window_length(sdpa.sliding_window_length());
      }
      return absl::OkStatus();
    };

    if (!sdpa.backward()) {
      if (!sdpa.has_result_o()) {
        return absl::InvalidArgumentError(absl::StrCat(
            "hipDNN graph node '", node.name(), "' has no output."));
      }
      fe::graph::SdpaAttributes attributes;
      ABSL_RETURN_IF_ERROR(configure(attributes));
      attributes.set_generate_stats(sdpa.has_result_stats());
      std::array<TensorPtr, 2> results = graph.sdpa(q, k, v, attributes);
      ABSL_RETURN_IF_ERROR(Adopt(sdpa.result_o(), std::move(results[0])));
      if (sdpa.has_result_stats()) {
        ABSL_RETURN_IF_ERROR(Adopt(sdpa.result_stats(), std::move(results[1])));
      }
      return absl::OkStatus();
    }

    if (!sdpa.has_o() || !sdpa.has_d_o() || !sdpa.has_stats() ||
        !sdpa.has_result_dq() || !sdpa.has_result_dk() ||
        !sdpa.has_result_dv()) {
      return absl::InvalidArgumentError(
          absl::StrCat("hipDNN graph node '", node.name(),
                       "' is missing an operand of backward attention."));
    }
    ABSL_ASSIGN_OR_RETURN(TensorPtr o, Input(sdpa.o()));
    ABSL_ASSIGN_OR_RETURN(TensorPtr d_o, Input(sdpa.d_o()));
    ABSL_ASSIGN_OR_RETURN(TensorPtr stats, Input(sdpa.stats()));
    fe::graph::SdpaBackwardAttributes attributes;
    ABSL_RETURN_IF_ERROR(configure(attributes));
    attributes.set_compute_data_type(fe::DataType::FLOAT);
    if (sdpa.has_result_dbias()) {
      ABSL_ASSIGN_OR_RETURN(TensorPtr dbias, Input(sdpa.result_dbias()));
      attributes.set_dbias(dbias);
    }
    if (sdpa.has_max_total_seq_len_q()) {
      attributes.set_max_total_seq_len_q(sdpa.max_total_seq_len_q());
    }
    if (sdpa.has_max_total_seq_len_kv()) {
      attributes.set_max_total_seq_len_kv(sdpa.max_total_seq_len_kv());
    }
    std::array<TensorPtr, 3> results =
        graph.sdpa_backward(q, k, v, o, d_o, stats, attributes);
    ABSL_RETURN_IF_ERROR(Adopt(sdpa.result_dq(), std::move(results[0])));
    ABSL_RETURN_IF_ERROR(Adopt(sdpa.result_dk(), std::move(results[1])));
    return Adopt(sdpa.result_dv(), std::move(results[2]));
  }

  absl::Status AddLayerNorm(const HipDnnNodeSpec& node,
                            fe::graph::Graph& graph) {
    const HipDnnLayerNormSpec& norm = node.layer_norm();
    ABSL_ASSIGN_OR_RETURN(TensorPtr x, Input(norm.x()));
    ABSL_ASSIGN_OR_RETURN(TensorPtr scale, Input(norm.scale()));

    if (norm.kind() == HipDnnLayerNormSpec::BWD) {
      if (!norm.has_dy() || !norm.has_mean() || !norm.has_inv_variance() ||
          !norm.has_result_dscale() || !norm.has_result_dbias()) {
        return absl::InvalidArgumentError(
            absl::StrCat("hipDNN graph node '", node.name(),
                         "' is missing an operand of backward layer norm."));
      }
      ABSL_ASSIGN_OR_RETURN(TensorPtr dy, Input(norm.dy()));
      ABSL_ASSIGN_OR_RETURN(TensorPtr mean, Input(norm.mean()));
      ABSL_ASSIGN_OR_RETURN(TensorPtr inv_variance, Input(norm.inv_variance()));
      fe::graph::LayernormBackwardAttributes attributes;
      attributes.set_name(node.name())
          .set_mean(mean)
          .set_inv_variance(inv_variance)
          .set_normalized_dim_count(norm.normalized_dim_count())
          .set_compute_data_type(fe::DataType::FLOAT);
      std::array<TensorPtr, 3> results =
          graph.layernorm_backward(dy, x, scale, attributes);
      ABSL_RETURN_IF_ERROR(Adopt(norm.result(), std::move(results[0])));
      ABSL_RETURN_IF_ERROR(Adopt(norm.result_dscale(), std::move(results[1])));
      return Adopt(norm.result_dbias(), std::move(results[2]));
    }

    const bool training = norm.kind() == HipDnnLayerNormSpec::FWD_TRAIN;
    if (norm.kind() != HipDnnLayerNormSpec::FWD_INFER && !training) {
      return absl::InvalidArgumentError(absl::StrCat(
          "hipDNN graph node '", node.name(), "' has no layer-norm kind."));
    }
    if (!norm.has_bias() || !norm.has_epsilon() ||
        (training && (!norm.has_mean() || !norm.has_inv_variance()))) {
      return absl::InvalidArgumentError(
          absl::StrCat("hipDNN graph node '", node.name(),
                       "' is missing an operand of forward layer norm."));
    }
    ABSL_ASSIGN_OR_RETURN(TensorPtr bias, Input(norm.bias()));
    ABSL_ASSIGN_OR_RETURN(TensorPtr epsilon, Input(norm.epsilon()));
    fe::graph::LayernormAttributes attributes;
    attributes.set_name(node.name())
        .set_forward_phase(training ? fe::NormFwdPhase::TRAINING
                                    : fe::NormFwdPhase::INFERENCE)
        .set_epsilon(epsilon)
        .set_normalized_dim_count(norm.normalized_dim_count())
        .set_compute_data_type(fe::DataType::FLOAT);
    std::array<TensorPtr, 3> results =
        graph.layernorm(x, scale, bias, attributes);
    ABSL_RETURN_IF_ERROR(Adopt(norm.result(), std::move(results[0])));
    if (training) {
      ABSL_RETURN_IF_ERROR(Adopt(norm.mean(), std::move(results[1])));
      ABSL_RETURN_IF_ERROR(Adopt(norm.inv_variance(), std::move(results[2])));
    }
    return absl::OkStatus();
  }

  const HipDnnGraphSpec& spec_;
  std::vector<TensorPtr> tensors_;
  std::vector<bool> node_created_;
  int64_t operand_count_ = 0;
};

// Returns the directory the HIP runtime of this process was loaded from, as an
// absolute path, or an empty path if that cannot be determined.
std::filesystem::path LoadedHipRuntimeDirectory() {
  std::string name;
  dl_iterate_phdr(
      [](struct dl_phdr_info* info, size_t /*size*/, void* data) {
        absl::string_view path =
            info->dlpi_name != nullptr ? info->dlpi_name : "";
        const size_t slash = path.rfind('/');
        const absl::string_view file =
            slash == absl::string_view::npos ? path : path.substr(slash + 1);
        if (!file.starts_with("libamdhip64.so")) {
          return 0;
        }
        *static_cast<std::string*>(data) = std::string(path);
        return 1;
      },
      &name);
  if (name.empty()) {
    return {};
  }
  std::error_code error;
  const std::filesystem::path absolute =
      std::filesystem::absolute(std::filesystem::path(name), error);
  if (error) {
    return {};
  }
  return absolute.parent_path();
}

// hipDNN looks for its backend library next to the module that calls it, next
// to the HIP runtime, and finally through the dynamic loader's search path.
// When ROCm is found through an rpath that is relative to the working
// directory, as in a Bazel runfiles tree, all three miss: hipDNN does not
// trust the relative location the loader reports for the HIP runtime, and the
// loader's search uses the rpath of the shared object this file ends up in,
// which need not have one. The ROCm libraries of such a tree are in a single
// directory, so if the backend sits next to the HIP runtime this process has
// already loaded, hipDNN is told to look there. An explicit
// HIPDNN_BACKEND_LIBRARY_PATH always wins.
void MaybeHintBackendLibraryDirectory() {
  if (std::getenv("HIPDNN_BACKEND_LIBRARY_PATH") != nullptr) {
    return;
  }
  const std::filesystem::path directory = LoadedHipRuntimeDirectory();
  if (directory.empty()) {
    return;
  }
  std::error_code error;
  if (!std::filesystem::exists(directory / "libhipdnn_backend.so", error) ||
      error) {
    return;
  }
  if (fe::setBackendLibraryPath_ext(directory)) {
    VLOG(1) << "Looking for the hipDNN backend next to the HIP runtime, in "
            << directory.string();
  }
}

// The range of the workspace-limit knob `engine_id` offers for `graph`.
std::optional<std::pair<int64_t, int64_t>> WorkspaceLimitRange(
    const fe::graph::Graph& graph, int64_t engine_id) {
  std::vector<fe::Knob> knobs;
  if (graph.get_knobs_for_engine(engine_id, knobs).is_bad()) {
    return std::nullopt;
  }
  for (const fe::Knob& knob : knobs) {
    if (knob.knobId() != kWorkspaceLimitKnob) {
      continue;
    }
    const fe::IConstraint* constraint = knob.constraint();
    if (constraint == nullptr ||
        constraint->kind() != fe::ConstraintKind::INT) {
      return std::nullopt;
    }
    const fe::IntConstraint* range =
        static_cast<const fe::IntConstraint*>(constraint);
    return std::make_pair(range->getMinValue(), range->getMaxValue());
  }
  return std::nullopt;
}

// The size of the buffer behind an operand tensor of a spec, in bytes, or
// nullopt for types hipDNN graphs do not have.
std::optional<int64_t> OperandByteSize(const HipDnnTensorSpec& tensor) {
  int64_t element_size = 0;
  switch (tensor.data_type()) {
    case dnn::DataType::kInt8:
      element_size = 1;
      break;
    case dnn::DataType::kHalf:
    case dnn::DataType::kBF16:
      element_size = 2;
      break;
    case dnn::DataType::kFloat:
    case dnn::DataType::kInt32:
      element_size = 4;
      break;
    case dnn::DataType::kDouble:
    case dnn::DataType::kInt64:
      element_size = 8;
      break;
    default:
      return std::nullopt;
  }
  int64_t byte_size = element_size;
  for (const int64_t dim : tensor.dims()) {
    if (dim <= 0) {
      return std::nullopt;
    }
    byte_size *= dim;
  }
  return byte_size;
}

double NowMs() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// Device memory for the operands of a measurement. It comes from `allocator`
// if there is one (the memory pool of the client, which may have taken most
// of the device's memory already) and from the device itself otherwise, and
// is given back when the object goes away, once everything entrained on
// `stream`, the stream the memory is used on, is done.
class ScratchMemory {
 public:
  ScratchMemory(StreamExecutor* executor, DeviceAddressAllocator* allocator,
                Stream* stream)
      : executor_(executor), allocator_(allocator), stream_(stream) {}

  ~ScratchMemory() {
    // Also on the way out of a measurement that failed half way.
    stream_->BlockHostUntilDone().IgnoreError();
    pooled_.clear();
    for (DeviceAddressBase& memory : unpooled_) {
      executor_->Deallocate(&memory);
    }
  }

  ScratchMemory(const ScratchMemory&) = delete;
  ScratchMemory& operator=(const ScratchMemory&) = delete;

  // Returns `byte_size` bytes. A measurement is optional, so this neither
  // waits nor retries: without memory the result is kResourceExhausted.
  absl::StatusOr<DeviceAddressBase> Allocate(int64_t byte_size) {
    if (byte_size <= 0) {
      return DeviceAddressBase();
    }
    if (allocator_ != nullptr) {
      absl::StatusOr<ScopedDeviceAddress<uint8_t>> memory =
          allocator_->Allocate(executor_->device_ordinal(), byte_size,
                               /*retry_on_failure=*/false);
      if (!memory.ok() || memory->is_null()) {
        return absl::ResourceExhaustedError(absl::StrCat(
            "No device memory for ", byte_size, " bytes of scratch space."));
      }
      pooled_.push_back(std::move(memory).value());
      return DeviceAddressBase(pooled_.back().cref());
    }
    DeviceAddressBase memory = executor_->Allocate(byte_size);
    if (memory.is_null()) {
      return absl::ResourceExhaustedError(absl::StrCat(
          "No device memory for ", byte_size, " bytes of scratch space."));
    }
    unpooled_.push_back(memory);
    return memory;
  }

 private:
  StreamExecutor* executor_;
  DeviceAddressAllocator* allocator_;
  Stream* stream_;
  std::vector<ScopedDeviceAddress<uint8_t>> pooled_;
  std::vector<DeviceAddressBase> unpooled_;
};

// What it took to run something on the device, in milliseconds.
struct RunTimes {
  // The first run: a plan may choose and load its kernels in it.
  double first_ms = 0;
  // The fastest one of the runs after it.
  double fastest_ms = 0;
};

// Runs `run`, which entrains work on `stream`, until the fastest run is
// known: see kMinTimedRuns.
template <typename Run>
absl::StatusOr<RunTimes> TimeRuns(Stream& stream, Run&& run) {
  RunTimes times;
  double start_ms = NowMs();
  ABSL_RETURN_IF_ERROR(run());
  ABSL_RETURN_IF_ERROR(stream.BlockHostUntilDone());
  times.first_ms = NowMs() - start_ms;
  double total_ms = 0;
  for (int i = 0; i < kMaxTimedRuns; ++i) {
    if (i >= kMinTimedRuns && total_ms >= kTimedRunsBudgetMs) {
      break;
    }
    start_ms = NowMs();
    ABSL_RETURN_IF_ERROR(run());
    ABSL_RETURN_IF_ERROR(stream.BlockHostUntilDone());
    const double elapsed_ms = NowMs() - start_ms;
    total_ms += elapsed_ms;
    times.fastest_ms =
        i == 0 ? elapsed_ms : std::min(times.fastest_ms, elapsed_ms);
  }
  return times;
}

class HipDnnImpl;

// A hipDNN handle that is locked, has the executor's device activated and is
// bound to a stream.
class ScopedHandle {
 public:
  ScopedHandle(std::unique_ptr<absl::MutexLock> lock,
               std::unique_ptr<ActivateContext> context, hipdnnHandle_t handle)
      : lock_(std::move(lock)), context_(std::move(context)), handle_(handle) {}

  hipdnnHandle_t get() const { return handle_; }

 private:
  // Destroyed in reverse order: the context is deactivated before the handle
  // is unlocked.
  std::unique_ptr<absl::MutexLock> lock_;
  std::unique_ptr<ActivateContext> context_;
  hipdnnHandle_t handle_;
};

class HipDnnImpl : public HipDnn {
 public:
  explicit HipDnnImpl(StreamExecutor* executor) : executor_(executor) {}

  ~HipDnnImpl() override {
    absl::MutexLock lock(&mu_);
    if (handle_ != nullptr) {
      std::unique_ptr<ActivateContext> context = executor_->Activate();
      try {
        handle_.reset();
      } catch (...) {
        LOG(ERROR) << "hipDNN threw while its handle was destroyed.";
      }
    }
  }

  absl::StatusOr<HipDnnInfo> Info() override {
    return NoThrow("querying its version", [&]() -> absl::StatusOr<HipDnnInfo> {
      absl::MutexLock lock(&mu_);
      ABSL_RETURN_IF_ERROR(EnsureHandleLocked());
      return info_;
    });
  }

  absl::StatusOr<HipDnnPlanInfo> Probe(
      const HipDnnGraphSpec& spec, const HipDnnPlanRequest& request) override {
    return NoThrow("building a plan", [&]() -> absl::StatusOr<HipDnnPlanInfo> {
      if (request.measure && !request.engine_id.has_value()) {
        if (request.remembered_only) {
          return RememberedPlan(spec, request);
        }
        absl::StatusOr<std::optional<HipDnnPlanInfo>> measured =
            MeasuredPlan(spec, request);
        if (measured.ok() && measured->has_value()) {
          return **measured;
        }
        // The measurement is an optimization: without one, the heuristic
        // chooses, and reports what is wrong with the graph if something is.
        if (!measured.ok()) {
          VLOG(1) << "hipDNN could not measure graph " << spec.name() << ": "
                  << measured.status();
        }
      }
      HipDnnPlanInfo plan;
      ABSL_RETURN_IF_ERROR(BuildPlan(spec, request.require_determinism,
                                     request.engine_id,
                                     /*workspace_limit=*/std::nullopt,
                                     /*stream=*/nullptr, &plan)
                               .status());
      return plan;
    });
  }

  absl::StatusOr<double> MeasureCopy(
      int64_t byte_size, DeviceAddressAllocator* allocator,
      const HipDnnMeasurementCache& cache) override {
    if (byte_size <= 0) {
      return 0.0;
    }
    absl::MutexLock lock(&measure_mu_);
    if (auto it = copy_ms_.find(byte_size); it != copy_ms_.end()) {
      return it->second;
    }
    HipDnnMeasuredCopy measured;
    measured.set_device(DeviceIdentity());
    measured.set_byte_size(byte_size);
    if (cache.reads()) {
      if (const std::optional<HipDnnMeasuredCopy> kept =
              LoadHipDnnMeasuredCopy(cache.directory, measured)) {
        measurements_reused_.fetch_add(1, std::memory_order_relaxed);
        VLOG(2) << "hipDNN copy from the measurement cache: " << byte_size
                << " bytes in " << kept->copy_ms() << " ms";
        copy_ms_.emplace(byte_size, kept->copy_ms());
        return kept->copy_ms();
      }
    }
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<Stream> stream,
                          executor_->CreateStream());
    ScratchMemory scratch(executor_, allocator, stream.get());
    ABSL_ASSIGN_OR_RETURN(DeviceAddressBase source,
                          scratch.Allocate(byte_size));
    ABSL_ASSIGN_OR_RETURN(DeviceAddressBase destination,
                          scratch.Allocate(byte_size));
    ABSL_RETURN_IF_ERROR(stream->MemZero(&source, byte_size));
    ABSL_RETURN_IF_ERROR(stream->MemZero(&destination, byte_size));
    ABSL_ASSIGN_OR_RETURN(const RunTimes copy, TimeRuns(*stream, [&]() {
                            return stream->MemcpyD2D(&destination, source,
                                                     byte_size);
                          }));
    VLOG(2) << "hipDNN copy measured: " << byte_size << " bytes in "
            << copy.fastest_ms << " ms";
    copy_ms_.emplace(byte_size, copy.fastest_ms);
    if (cache.writes()) {
      measured.set_copy_ms(copy.fastest_ms);
      StoreHipDnnMeasuredCopy(cache.directory, measured);
    }
    return copy.fastest_ms;
  }

  absl::StatusOr<std::string> Compile(
      const HipDnnGraphSpec& spec, const HipDnnPlanRequest& request) override {
    ABSL_ASSIGN_OR_RETURN(const HipDnnPlanInfo plan, Probe(spec, request));
    ABSL_ASSIGN_OR_RETURN(const HipDnnInfo info, Info());
    HipDnnCompiledGraph compiled;
    *compiled.mutable_spec() = spec;
    compiled.set_engine_id(plan.engine_id);
    compiled.set_engine_name(plan.engine_name);
    compiled.set_workspace_size(plan.workspace_size);
    compiled.set_require_determinism(request.require_determinism);
    compiled.set_compiled_with(info.Identity());
    std::string serialized;
    if (!tsl::SerializeToStringDeterministic(compiled, &serialized)) {
      return absl::InternalError("Failed to serialize a hipDNN graph.");
    }
    return serialized;
  }

  absl::StatusOr<std::unique_ptr<dnn::DnnGraph>> Load(
      Stream& stream, absl::string_view serialized_compiled_graph) override;

  absl::StatusOr<std::unique_ptr<const dnn::NormRunner>> NormRunner(
      const HipDnnGraphSpec& spec, int64_t engine_id,
      int64_t workspace_size) override;

  HipDnnStats stats() const override {
    HipDnnStats stats;
    stats.plans_built = plans_built_.load(std::memory_order_relaxed);
    stats.graphs_loaded = graphs_loaded_.load(std::memory_order_relaxed);
    stats.executions = executions_.load(std::memory_order_relaxed);
    stats.graphs_measured = graphs_measured_.load(std::memory_order_relaxed);
    stats.measurements_reused =
        measurements_reused_.load(std::memory_order_relaxed);
    stats.stream_bindings = stream_bindings_.load(std::memory_order_relaxed);
    return stats;
  }

  void NotifyStreamDestroyed(Stream* stream) override {
    if (stream == nullptr) {
      return;
    }
    const hipStream_t hip_stream =
        static_cast<hipStream_t>(stream->platform_specific_handle().stream);
    absl::MutexLock lock(&mu_);
    if (bound_stream_.has_value() && *bound_stream_ == hip_stream) {
      bound_stream_.reset();
    }
  }

  // Executes a built plan on `stream`. `operands` are the XLA operands the
  // graph binds, in order; `workspace` must be at least as large as the plan
  // needs. The executions of a measurement are not `counted`: the counter
  // says what ran for a program.
  absl::Status Execute(const BuiltGraph& built, Stream& stream,
                       absl::Span<const DeviceAddressBase> operands,
                       DeviceAddressBase workspace, const int64_t* dropout_seed,
                       const int64_t* dropout_offset, bool counted = true);

 private:
  absl::Status EnsureHandle() ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(&mu_);
    return EnsureHandleLocked();
  }

  // Creates the hipDNN handle on first use. A failure is remembered: the
  // frontend resolves its backend once per process.
  absl::Status EnsureHandleLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    if (initialized_) {
      return init_status_;
    }
    initialized_ = true;
    MaybeHintBackendLibraryDirectory();
    std::unique_ptr<ActivateContext> context = executor_->Activate();
    fe::Error error = fe::createHipdnnHandle(handle_);
    if (error.is_bad()) {
      handle_.reset();
      init_status_ = absl::FailedPreconditionError(absl::StrCat(
          "hipDNN is not available: ", error.get_message(),
          ". --xla_gpu_enable_hipdnn needs libhipdnn_backend.so and its "
          "engine plugins from ROCm 10.3 or later (hipDNN ",
          HIPDNN_FRONTEND_VERSION_STRING,
          " was used to build XLA); set HIPDNN_BACKEND_LIBRARY_PATH to the "
          "directory that contains the library if it is not on the library "
          "search path."));
      LOG(WARNING) << init_status_.message();
      return init_status_;
    }

    info_.frontend_version = HIPDNN_FRONTEND_VERSION_STRING;
    const char* backend_version = fe::detail::hipdnnBackend()->versionString();
    info_.backend_version = backend_version != nullptr ? backend_version : "";
    std::vector<std::filesystem::path> plugin_paths;
    if (fe::getLoadedEnginePluginPaths(*handle_, plugin_paths).is_good()) {
      for (const std::filesystem::path& path : plugin_paths) {
        info_.engine_plugins.push_back(path.filename().string());
      }
      std::sort(info_.engine_plugins.begin(), info_.engine_plugins.end());
    }
    if (info_.engine_plugins.empty()) {
      LOG(WARNING) << "hipDNN " << info_.backend_version
                   << " loaded no engine plugins; it cannot run any graph. "
                      "Check HIPDNN_PLUGIN_DIR and the hipdnn_plugins "
                      "directory next to libhipdnn_backend.so.";
    }
    VLOG(1) << "hipDNN initialized: " << info_.Identity() << ", backend "
            << fe::detail::resolveBackendLibraryPath().string();
    init_status_ = absl::OkStatus();
    return init_status_;
  }

  // Builds `spec` and a plan for it, and describes the plan in `plan`. With
  // `engine_id` unset, hipDNN's heuristic picks the engine. Otherwise the plan
  // is built with that engine, and with its workspace limited to
  // `workspace_limit` if that is set. A `candidate` is one of the plans a
  // measurement compares: it is not announced as the plan of the graph.
  absl::StatusOr<std::unique_ptr<BuiltGraph>> BuildPlan(
      const HipDnnGraphSpec& spec, bool require_determinism,
      std::optional<int64_t> engine_id, std::optional<int64_t> workspace_limit,
      Stream* stream, HipDnnPlanInfo* plan, bool candidate = false) {
    // hipDNN's frontend resolves its backend library on its first call of any
    // kind, and creating a graph object is one. Create the handle before
    // that: creating it is what tells the frontend where to look.
    ABSL_RETURN_IF_ERROR(EnsureHandle());
    auto built = std::make_unique<BuiltGraph>();
    ABSL_RETURN_IF_ERROR(SpecGraphBuilder(spec).Build(built.get()));
    fe::graph::Graph& graph = built->graph;
    ABSL_RETURN_IF_ERROR(ToStatus(graph.validate(), "invalid graph"));

    ABSL_ASSIGN_OR_RETURN(ScopedHandle handle, Acquire(stream));
    ABSL_RETURN_IF_ERROR(ToStatus(graph.build_operation_graph(handle.get()),
                                  "cannot lower the graph"));
    if (require_determinism) {
      // Engines that do not declare themselves deterministic are filtered
      // out; an engine named below fails check_support() if it is one of them.
      graph.deselect_numeric_notes({fe::NumericalNote::NONDETERMINISTIC});
    }

    if (!engine_id.has_value()) {
      ABSL_RETURN_IF_ERROR(
          ToStatus(graph.create_execution_plans({fe::HeuristicMode::A}),
                   "no engine accepts the graph"));
    } else {
      std::vector<fe::KnobSetting> knobs;
      const std::optional<std::pair<int64_t, int64_t>> range =
          WorkspaceLimitRange(graph, *engine_id);
      if (range.has_value()) {
        // Without the knob the provider sizes the plan from MIOpen's find
        // database, which changes as MIOpen runs. Naming the limit keeps the
        // plan's workspace within what XLA reserved; with no reservation yet,
        // take the maximum, as the heuristic does.
        int64_t limit = range->second;
        if (workspace_limit.has_value()) {
          if (*workspace_limit < range->first) {
            return absl::FailedPreconditionError(absl::StrCat(
                "hipDNN graph '", spec.name(), "' now needs a workspace of at ",
                "least ", range->first, " bytes, but ", *workspace_limit,
                " bytes were reserved when it was compiled. Recompile the "
                "program."));
          }
          limit = std::min(*workspace_limit, range->second);
        }
        knobs.emplace_back(kWorkspaceLimitKnob, limit);
      }
      ABSL_RETURN_IF_ERROR(
          ToStatus(graph.create_execution_plan_ext(*engine_id, knobs),
                   "the recorded engine does not accept the graph"));
    }
    ABSL_RETURN_IF_ERROR(ToStatus(
        graph.check_support(), require_determinism
                                   ? "no deterministic engine accepts the graph"
                                   : "no engine accepts the graph"));
    ABSL_RETURN_IF_ERROR(
        ToStatus(graph.build_plans(), "cannot build an execution plan"));

    ABSL_RETURN_IF_ERROR(
        ToStatus(graph.get_execution_plan_engine_id(plan->engine_id),
                 "cannot identify the selected engine"));
    if (engine_id.has_value() && plan->engine_id != *engine_id) {
      return absl::UnimplementedError(
          absl::StrCat("hipDNN built graph '", spec.name(), "' with engine ",
                       plan->engine_id, " instead of the requested engine ",
                       *engine_id, "."));
    }
    if (graph.get_plan_name(handle.get(), plan->engine_name).is_bad()) {
      plan->engine_name = absl::StrCat("engine ", plan->engine_id);
    }
    ABSL_RETURN_IF_ERROR(
        ToStatus(graph.get_workspace_size(plan->workspace_size),
                 "cannot query the workspace size"));
    if (plan->workspace_size < 0) {
      return absl::InternalError(absl::StrCat("hipDNN reported a workspace of ",
                                              plan->workspace_size, " bytes."));
    }
    plans_built_.fetch_add(1, std::memory_order_relaxed);
    VLOG(candidate ? 2 : 1)
        << (candidate ? "hipDNN candidate plan built: graph="
                      : "hipDNN plan built: graph=")
        << spec.name() << " engine=" << plan->engine_name << " ("
        << plan->engine_id << ") workspace=" << plan->workspace_size
        << (require_determinism ? " deterministic" : "");
    return built;
  }

  // The engines that accept `spec`, in the order of hipDNN's heuristic.
  absl::StatusOr<std::vector<int64_t>> RankedEngines(
      const HipDnnGraphSpec& spec) {
    ABSL_RETURN_IF_ERROR(EnsureHandle());
    BuiltGraph built;
    ABSL_RETURN_IF_ERROR(SpecGraphBuilder(spec).Build(&built));
    ABSL_RETURN_IF_ERROR(ToStatus(built.graph.validate(), "invalid graph"));
    ABSL_ASSIGN_OR_RETURN(ScopedHandle handle, Acquire(/*stream=*/nullptr));
    ABSL_RETURN_IF_ERROR(
        ToStatus(built.graph.build_operation_graph(handle.get()),
                 "cannot lower the graph"));
    std::vector<int64_t> engines;
    ABSL_RETURN_IF_ERROR(ToStatus(built.graph.get_ranked_engine_ids(engines),
                                  "no engine accepts the graph"));
    return engines;
  }

  // Allocates the operands of `spec` from `scratch` and gives them values a
  // graph can run on. Returns nullopt for graphs whose operands cannot be
  // made up.
  absl::StatusOr<std::optional<std::vector<DeviceAddressBase>>> ScratchOperands(
      const HipDnnGraphSpec& spec, Stream& stream, ScratchMemory& scratch) {
    std::vector<DeviceAddressBase> operands;
    for (const HipDnnTensorSpec& tensor : spec.tensors()) {
      if (tensor.has_ragged_offset()) {
        // Packed sequences: the offsets would have to describe a valid
        // packing.
        return std::nullopt;
      }
      if (tensor.kind() != HipDnnTensorSpec::OPERAND) {
        continue;
      }
      const std::optional<int64_t> byte_size = OperandByteSize(tensor);
      if (!byte_size.has_value()) {
        return std::nullopt;
      }
      if (tensor.operand_index() >= static_cast<int64_t>(operands.size())) {
        operands.resize(tensor.operand_index() + 1);
      }
      ABSL_ASSIGN_OR_RETURN(DeviceAddressBase memory,
                            scratch.Allocate(*byte_size));
      // What a kernel takes does not depend on the values it computes with,
      // so zeros do for everything that is data.
      ABSL_RETURN_IF_ERROR(stream.MemZero(&memory, *byte_size));
      operands[tensor.operand_index()] = memory;
    }
    // Sequence lengths are data that decides how much work attention does,
    // and the engines differ in what they make of short sequences. A program
    // that passes lengths has sequences of different lengths: the scratch
    // lengths are spread evenly from short to full over the batch, the same
    // way for queries and keys.
    for (const HipDnnNodeSpec& node : spec.nodes()) {
      if (!node.has_sdpa()) {
        continue;
      }
      const HipDnnSdpaSpec& sdpa = node.sdpa();
      auto fill_lengths = [&](int lengths, int sequence) -> absl::Status {
        const HipDnnTensorSpec& tensor = spec.tensors(lengths);
        if (tensor.kind() != HipDnnTensorSpec::OPERAND ||
            tensor.data_type() != dnn::DataType::kInt32 ||
            spec.tensors(sequence).dims_size() != 4) {
          return absl::InternalError("Unexpected sequence lengths.");
        }
        const int64_t count = *OperandByteSize(tensor) / sizeof(int32_t);
        const int64_t full_length = spec.tensors(sequence).dims(2);
        std::vector<int32_t> values(count);
        for (int64_t i = 0; i < count; ++i) {
          values[i] = static_cast<int32_t>(
              std::max<int64_t>(1, full_length * (i + 1) / count));
        }
        DeviceAddressBase memory = operands[tensor.operand_index()];
        ABSL_RETURN_IF_ERROR(
            stream.Memcpy(&memory, values.data(), count * sizeof(int32_t)));
        // `values` is read until the copy is done.
        return stream.BlockHostUntilDone();
      };
      if (sdpa.has_seq_len_q()) {
        ABSL_RETURN_IF_ERROR(fill_lengths(sdpa.seq_len_q(), sdpa.q()));
      }
      if (sdpa.has_seq_len_kv()) {
        ABSL_RETURN_IF_ERROR(fill_lengths(sdpa.seq_len_kv(), sdpa.k()));
      }
    }
    ABSL_RETURN_IF_ERROR(stream.BlockHostUntilDone());
    return operands;
  }

  // Runs `spec` with every engine that accepts it and returns the plan of the
  // fastest one, or nullopt if the graph cannot be measured. See
  // HipDnnPlanRequest::measure.
  absl::StatusOr<std::optional<HipDnnPlanInfo>> MeasuredPlan(
      const HipDnnGraphSpec& spec, const HipDnnPlanRequest& request)
      ABSL_LOCKS_EXCLUDED(measure_mu_) {
    std::string key;
    if (!tsl::SerializeToStringDeterministic(spec, &key)) {
      return absl::InternalError("Failed to serialize a hipDNN graph.");
    }
    key.push_back(request.require_determinism ? 'D' : 'N');
    // One measurement at a time: they would slow each other down.
    absl::MutexLock lock(&measure_mu_);
    if (auto it = measured_.find(key); it != measured_.end()) {
      return std::optional<HipDnnPlanInfo>(it->second);
    }

    // What an earlier process found, where the request says to look.
    HipDnnMeasuredGraph measured;
    if (request.cache.reads() || request.cache.writes()) {
      ABSL_ASSIGN_OR_RETURN(const HipDnnInfo info, Info());
      *measured.mutable_spec() = spec;
      measured.set_require_determinism(request.require_determinism);
      measured.set_measured_with(info.Identity());
      measured.set_device(DeviceIdentity());
    }
    if (request.cache.reads()) {
      if (std::optional<HipDnnPlanInfo> kept =
              KeptPlan(spec, request, measured)) {
        measured_.emplace(std::move(key), *kept);
        return kept;
      }
    }

    ABSL_ASSIGN_OR_RETURN(const std::vector<int64_t> engines,
                          RankedEngines(spec));
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<Stream> stream,
                          executor_->CreateStream());
    ScratchMemory scratch(executor_, request.allocator, stream.get());
    ABSL_ASSIGN_OR_RETURN(
        const std::optional<std::vector<DeviceAddressBase>> operands,
        ScratchOperands(spec, *stream, scratch));
    if (!operands.has_value()) {
      return std::nullopt;
    }
    // hipDNN reads the dropout state while a graph executes.
    const int64_t dropout_seed = 0;
    const int64_t dropout_offset = 0;

    std::optional<HipDnnPlanInfo> best;
    DeviceAddressBase workspace;
    std::string timings;
    for (const int64_t engine : engines) {
      HipDnnPlanInfo plan;
      absl::StatusOr<std::unique_ptr<BuiltGraph>> built =
          BuildPlan(spec, request.require_determinism, engine,
                    /*workspace_limit=*/std::nullopt, stream.get(), &plan,
                    /*candidate=*/true);
      if (!built.ok()) {
        // An engine that is filtered out, or that does not build after all.
        VLOG(2) << "hipDNN engine " << engine << " does not take graph "
                << spec.name() << ": " << built.status();
        continue;
      }
      if (plan.workspace_size > workspace.size()) {
        absl::StatusOr<DeviceAddressBase> larger =
            scratch.Allocate(plan.workspace_size);
        if (!larger.ok()) {
          VLOG(2) << "hipDNN engine " << plan.engine_name
                  << " is not measured: " << larger.status();
          continue;
        }
        workspace = *larger;
      }
      const absl::StatusOr<RunTimes> times = TimeRuns(*stream, [&]() {
        return Execute(
            **built, *stream, *operands,
            plan.workspace_size > 0 ? workspace : DeviceAddressBase(),
            &dropout_seed, &dropout_offset, /*counted=*/false);
      });
      if (!times.ok()) {
        VLOG(1) << "hipDNN engine " << plan.engine_name
                << " failed to run graph " << spec.name() << ": "
                << times.status();
        continue;
      }
      plan.execution_ms = times->fastest_ms;
      // The first run is where the time of a measurement goes: MIOpen
      // searches for its algorithm in it.
      absl::StrAppend(&timings, timings.empty() ? "" : ", ", plan.engine_name,
                      " ", times->fastest_ms, " ms (first run ",
                      times->first_ms, " ms)");
      if (!best.has_value() ||
          times->fastest_ms * kMinSpeedup < *best->execution_ms) {
        best = std::move(plan);
      }
    }
    // The handle must not keep pointing at the stream of the measurement.
    stream->BlockHostUntilDone().IgnoreError();
    Acquire(/*stream=*/nullptr).IgnoreError();
    if (!best.has_value()) {
      return std::nullopt;
    }
    graphs_measured_.fetch_add(1, std::memory_order_relaxed);
    VLOG(1) << "hipDNN plan measured: graph=" << spec.name()
            << " engine=" << best->engine_name << " (" << best->engine_id
            << ") workspace=" << best->workspace_size
            << (request.require_determinism ? " deterministic" : "")
            << " candidates=[" << timings << "]";
    measured_.emplace(std::move(key), *best);
    if (request.cache.writes()) {
      measured.set_engine_id(best->engine_id);
      measured.set_engine_name(best->engine_name);
      measured.set_execution_ms(*best->execution_ms);
      measured.set_candidates(timings);
      measured.set_workspace_size(best->workspace_size);
      StoreHipDnnMeasuredGraph(request.cache.directory, measured);
    }
    return best;
  }

  // What is remembered of a measurement of `spec`, without running or
  // building anything: see HipDnnPlanRequest::remembered_only.
  absl::StatusOr<HipDnnPlanInfo> RememberedPlan(
      const HipDnnGraphSpec& spec, const HipDnnPlanRequest& request)
      ABSL_LOCKS_EXCLUDED(measure_mu_) {
    std::string key;
    if (!tsl::SerializeToStringDeterministic(spec, &key)) {
      return absl::InternalError("Failed to serialize a hipDNN graph.");
    }
    key.push_back(request.require_determinism ? 'D' : 'N');
    absl::MutexLock lock(&measure_mu_);
    if (auto it = measured_.find(key); it != measured_.end()) {
      return it->second;
    }
    if (request.cache.reads()) {
      ABSL_ASSIGN_OR_RETURN(const HipDnnInfo info, Info());
      HipDnnMeasuredGraph measured;
      *measured.mutable_spec() = spec;
      measured.set_require_determinism(request.require_determinism);
      measured.set_measured_with(info.Identity());
      measured.set_device(DeviceIdentity());
      if (const std::optional<HipDnnMeasuredGraph> kept =
              LoadHipDnnMeasuredGraph(request.cache.directory, measured)) {
        HipDnnPlanInfo plan;
        plan.engine_id = kept->engine_id();
        plan.engine_name = kept->engine_name();
        plan.workspace_size = kept->workspace_size();
        plan.execution_ms = kept->execution_ms();
        return plan;
      }
    }
    return absl::NotFoundError(absl::StrCat(
        "hipDNN graph '", spec.name(), "' has not been measured."));
  }

  // The plan of the engine `request`'s measurement cache has for the graph
  // `measured` identifies, or nullopt if it has none that can be used.
  std::optional<HipDnnPlanInfo> KeptPlan(const HipDnnGraphSpec& spec,
                                         const HipDnnPlanRequest& request,
                                         const HipDnnMeasuredGraph& measured) {
    const std::optional<HipDnnMeasuredGraph> kept =
        LoadHipDnnMeasuredGraph(request.cache.directory, measured);
    if (!kept.has_value()) {
      return std::nullopt;
    }
    // The plan is built all the same: it says what the engine needs as a
    // workspace now, and whether the engine still takes the graph at all. An
    // entry is from a hipDNN with the same versions, not from the same files.
    HipDnnPlanInfo plan;
    const absl::Status built =
        BuildPlan(spec, request.require_determinism, kept->engine_id(),
                  /*workspace_limit=*/std::nullopt, /*stream=*/nullptr, &plan,
                  /*candidate=*/true)
            .status();
    if (!built.ok()) {
      VLOG(1) << "hipDNN engine " << kept->engine_name()
              << " of the measurement cache does not take graph "
              << spec.name() << " any more: " << built;
      return std::nullopt;
    }
    plan.execution_ms = kept->execution_ms();
    measurements_reused_.fetch_add(1, std::memory_order_relaxed);
    VLOG(1) << "hipDNN plan from the measurement cache: graph=" << spec.name()
            << " engine=" << plan.engine_name << " (" << plan.engine_id
            << ") workspace=" << plan.workspace_size
            << (request.require_determinism ? " deterministic" : "")
            << " measured=" << kept->execution_ms() << " ms";
    return plan;
  }

  // What tells the device of a measurement from other devices.
  std::string DeviceIdentity() const {
    const DeviceDescription& device = executor_->GetDeviceDescription();
    return absl::StrCat(device.name(), ", ", device.platform_version(), ", ",
                        device.model_str());
  }

  // Locks the handle, creating it if necessary, activates the device and binds
  // the handle to `stream` (the default stream if null) unless it is bound to
  // that stream already. Nothing that needs the executor's own lock may run
  // while the handle is held: NotifyStreamDestroyed() is called under it.
  absl::StatusOr<ScopedHandle> Acquire(Stream* stream)
      ABSL_NO_THREAD_SAFETY_ANALYSIS {
    auto lock = std::make_unique<absl::MutexLock>(&mu_);
    ABSL_RETURN_IF_ERROR(EnsureHandleLocked());
    std::unique_ptr<ActivateContext> context = executor_->Activate();
    const hipStream_t hip_stream =
        stream != nullptr ? static_cast<hipStream_t>(
                                stream->platform_specific_handle().stream)
                          : nullptr;
    if (!bound_stream_.has_value() || *bound_stream_ != hip_stream) {
      // Not known until hipDNN has accepted the stream.
      bound_stream_.reset();
      ABSL_RETURN_IF_ERROR(
          ToStatus(fe::setHipdnnHandleStream(handle_, hip_stream),
                   "cannot bind the stream"));
      bound_stream_ = hip_stream;
      stream_bindings_.fetch_add(1, std::memory_order_relaxed);
    }
    return ScopedHandle(std::move(lock), std::move(context), *handle_);
  }

  StreamExecutor* executor_;
  absl::Mutex mu_;
  bool initialized_ ABSL_GUARDED_BY(mu_) = false;
  absl::Status init_status_ ABSL_GUARDED_BY(mu_);
  fe::HipdnnHandlePtr handle_ ABSL_GUARDED_BY(mu_);
  // The stream the handle is bound to; unset while that is not known. Null is
  // the default stream.
  std::optional<hipStream_t> bound_stream_ ABSL_GUARDED_BY(mu_);
  HipDnnInfo info_ ABSL_GUARDED_BY(mu_);
  // Serializes measurements and guards their results. Taken before `mu_`.
  absl::Mutex measure_mu_;
  // The plans measurements chose, by serialized graph and determinism.
  absl::flat_hash_map<std::string, HipDnnPlanInfo> measured_
      ABSL_GUARDED_BY(measure_mu_);
  // Copy times in milliseconds, by size in bytes.
  absl::flat_hash_map<int64_t, double> copy_ms_ ABSL_GUARDED_BY(measure_mu_);
  std::atomic<int64_t> plans_built_{0};
  std::atomic<int64_t> graphs_loaded_{0};
  std::atomic<int64_t> executions_{0};
  std::atomic<int64_t> graphs_measured_{0};
  std::atomic<int64_t> measurements_reused_{0};
  std::atomic<int64_t> stream_bindings_{0};
};

absl::Status HipDnnImpl::Execute(const BuiltGraph& built, Stream& stream,
                                 absl::Span<const DeviceAddressBase> operands,
                                 DeviceAddressBase workspace,
                                 const int64_t* dropout_seed,
                                 const int64_t* dropout_offset, bool counted) {
  return NoThrow("executing a graph", [&]() -> absl::Status {
    if (operands.size() != built.operand_count) {
      return absl::InvalidArgumentError(
          absl::StrCat("The hipDNN graph binds ", built.operand_count,
                       " operands, but ", operands.size(), " were passed."));
    }
    std::unordered_map<int64_t, void*> variant_pack;
    variant_pack.reserve(operands.size() + built.host_scalars.size());
    for (int64_t i = 0; i < operands.size(); ++i) {
      variant_pack[i + 1] = const_cast<void*>(operands[i].opaque());
    }
    for (const BuiltGraph::HostScalar& scalar : built.host_scalars) {
      const void* value = nullptr;
      switch (scalar.kind) {
        case HipDnnTensorSpec::CONSTANT_F32:
          value = &scalar.constant;
          break;
        case HipDnnTensorSpec::DROPOUT_SEED:
          value = dropout_seed;
          break;
        case HipDnnTensorSpec::DROPOUT_OFFSET:
          value = dropout_offset;
          break;
        default:
          break;
      }
      if (value == nullptr) {
        return absl::FailedPreconditionError(
            "The hipDNN graph uses dropout, but its dropout state was not "
            "initialized.");
      }
      // hipDNN only reads through the pointers of pass-by-value tensors.
      variant_pack[scalar.uid] = const_cast<void*>(value);
    }

    ABSL_ASSIGN_OR_RETURN(ScopedHandle handle, Acquire(&stream));
    ABSL_RETURN_IF_ERROR(ToStatus(
        built.graph.execute(handle.get(), variant_pack, workspace.opaque()),
        "graph execution failed"));
    if (counted) {
      executions_.fetch_add(1, std::memory_order_relaxed);
      VLOG(3) << "hipDNN graph executed: " << built.name;
    }
    return absl::OkStatus();
  });
}

// A hipDNN graph with a built plan, driven by CuDnnThunk.
class HipDnnGraph : public dnn::DnnGraph {
 public:
  HipDnnGraph(HipDnnImpl* hipdnn, std::unique_ptr<BuiltGraph> built,
              int64_t workspace_size)
      : hipdnn_(hipdnn),
        built_(std::move(built)),
        workspace_size_(workspace_size) {}

  // The plan was chosen when the graph was compiled and rebuilt when it was
  // loaded; there is nothing left to prepare or build.
  absl::Status Prepare(dnn::DnnSupport*, const DeviceDescription&,
                       const EngineOptions&) override {
    return absl::OkStatus();
  }
  absl::Status Build(dnn::DnnSupport*, const DeviceDescription&,
                     std::optional<int64_t>) override {
    return absl::OkStatus();
  }

  absl::Status Execute(Stream& stream, absl::Span<DeviceAddressBase> operands,
                       int64_t local_device_ordinal) const override {
    // The thunk passes the graph's operands, followed by the workspace if the
    // instruction has one (fusions only have one when it is not empty).
    DeviceAddressBase workspace;
    absl::Span<DeviceAddressBase> graph_operands = operands;
    if (operands.size() == built_->operand_count + 1) {
      workspace = operands.back();
      graph_operands = operands.first(operands.size() - 1);
    } else if (operands.size() != built_->operand_count) {
      return absl::InvalidArgumentError(
          absl::StrCat("The hipDNN graph binds ", built_->operand_count,
                       " operands and an optional workspace, but ",
                       operands.size(), " buffers were passed."));
    }
    if (workspace.size() < workspace_size_) {
      return absl::InternalError(absl::StrCat(
          "The hipDNN graph needs a workspace of ", workspace_size_,
          " bytes, but ", workspace.size(), " bytes were allocated."));
    }

    // hipDNN reads the seed and the offset while the graph executes, so
    // copies that outlive the call are enough.
    int64_t seed = 0;
    int64_t offset = 0;
    bool has_dropout = false;
    {
      absl::MutexLock lock(&dropout_mu_);
      if (dropout_offset_increment_ > 0) {
        if (local_device_ordinal < 0 ||
            local_device_ordinal >= dropout_offsets_.size()) {
          return absl::InternalError(
              absl::StrCat("The hipDNN graph has no dropout state for local "
                           "device ",
                           local_device_ordinal, "."));
        }
        dropout_offsets_[local_device_ordinal] += dropout_offset_increment_;
        seed = dropout_seed_;
        offset = dropout_offsets_[local_device_ordinal];
        has_dropout = true;
      }
    }
    return hipdnn_->Execute(
        *built_, stream, graph_operands,
        workspace_size_ > 0 ? workspace : DeviceAddressBase(),
        has_dropout ? &seed : nullptr, has_dropout ? &offset : nullptr);
  }

  void InitDropoutState(int64_t local_device_count, int64_t seed,
                        int64_t increment) override {
    absl::MutexLock lock(&dropout_mu_);
    dropout_seed_ = seed;
    dropout_offsets_.assign(local_device_count, 0);
    dropout_offset_increment_ = increment;
  }

  // hipDNN has no API that adds a graph to a hipGraph node by node, and its
  // MIOpen provider selects the convolution algorithm on the first execution,
  // which a stream capture cannot record.
  absl::StatusOr<bool> SupportsExplicitCommandBufferConstruction()
      const override {
    return false;
  }
  absl::Status PopulateOrUpdateRawCommandBuffer(Stream&,
                                                absl::Span<DeviceAddressBase>,
                                                RawCommandBufferHandle,
                                                bool) override {
    return absl::UnimplementedError(
        "hipDNN graphs cannot be added to a command buffer.");
  }

 private:
  HipDnnImpl* hipdnn_;  // Owned by the DNN support of the graph's executor.
  std::unique_ptr<BuiltGraph> built_;
  int64_t workspace_size_;

  mutable absl::Mutex dropout_mu_;
  int64_t dropout_seed_ ABSL_GUARDED_BY(dropout_mu_) = 0;
  mutable std::vector<int64_t> dropout_offsets_ ABSL_GUARDED_BY(dropout_mu_);
  int64_t dropout_offset_increment_ ABSL_GUARDED_BY(dropout_mu_) = 0;
};

// Runs a single-node layer-norm graph for NormThunk.
class HipDnnNormRunner : public dnn::NormRunner {
 public:
  HipDnnNormRunner(HipDnnImpl* hipdnn, std::unique_ptr<BuiltGraph> built,
                   HipDnnPlanInfo plan)
      : hipdnn_(hipdnn), built_(std::move(built)), plan_(std::move(plan)) {}

  std::string ToString() const override {
    return absl::StrCat("hipdnn:", plan_.engine_name);
  }

  size_t GetWorkspaceSize() const override { return plan_.workspace_size; }

  absl::StatusOr<dnn::AlgorithmDesc> ToAlgorithmDesc() const override {
    return dnn::AlgorithmDesc(plan_.engine_id, /*use_tensor_ops=*/false,
                              plan_.workspace_size);
  }

  absl::Status operator()(
      Stream* stream, dnn::ProfileResult* profile_result,
      DeviceAddressBase scratch_memory,
      std::vector<DeviceAddressBase> operands) const override {
    if (stream == nullptr) {
      return absl::InvalidArgumentError("A hipDNN norm runner needs a stream.");
    }
    if (profile_result != nullptr) {
      return absl::UnimplementedError(
          "hipDNN norm runners cannot be profiled.");
    }
    if (scratch_memory.size() < plan_.workspace_size) {
      return absl::InternalError(
          absl::StrCat("The hipDNN layer-norm graph needs a workspace of ",
                       plan_.workspace_size, " bytes, but ",
                       scratch_memory.size(), " bytes were allocated."));
    }
    return hipdnn_->Execute(
        *built_, *stream, operands,
        plan_.workspace_size > 0 ? scratch_memory : DeviceAddressBase(),
        /*dropout_seed=*/nullptr, /*dropout_offset=*/nullptr);
  }

 private:
  HipDnnImpl* hipdnn_;
  std::unique_ptr<BuiltGraph> built_;
  HipDnnPlanInfo plan_;
};

absl::StatusOr<std::unique_ptr<dnn::DnnGraph>> HipDnnImpl::Load(
    Stream& stream, absl::string_view serialized_compiled_graph) {
  return NoThrow(
      "loading a graph",
      [&]() -> absl::StatusOr<std::unique_ptr<dnn::DnnGraph>> {
        ABSL_ASSIGN_OR_RETURN(
            const HipDnnCompiledGraph compiled,
            ParseHipDnnCompiledGraph(serialized_compiled_graph));
        HipDnnPlanInfo plan;
        ABSL_ASSIGN_OR_RETURN(
            std::unique_ptr<BuiltGraph> built,
            BuildPlan(compiled.spec(), compiled.require_determinism(),
                      compiled.engine_id(), compiled.workspace_size(), &stream,
                      &plan));
        if (plan.workspace_size > compiled.workspace_size()) {
          return absl::FailedPreconditionError(absl::StrCat(
              "hipDNN graph '", compiled.spec().name(), "' (engine ",
              plan.engine_name, ") now needs a workspace of ",
              plan.workspace_size, " bytes, but ", compiled.workspace_size(),
              " bytes were reserved when it was compiled with ",
              compiled.compiled_with(), ". Recompile the program."));
        }
        graphs_loaded_.fetch_add(1, std::memory_order_relaxed);
        return std::make_unique<HipDnnGraph>(this, std::move(built),
                                             compiled.workspace_size());
      });
}

absl::StatusOr<std::unique_ptr<const dnn::NormRunner>> HipDnnImpl::NormRunner(
    const HipDnnGraphSpec& spec, int64_t engine_id, int64_t workspace_size) {
  return NoThrow(
      "building a layer-norm plan",
      [&]() -> absl::StatusOr<std::unique_ptr<const dnn::NormRunner>> {
        HipDnnPlanInfo plan;
        ABSL_ASSIGN_OR_RETURN(
            std::unique_ptr<BuiltGraph> built,
            BuildPlan(spec, /*require_determinism=*/false, engine_id,
                      workspace_size, /*stream=*/nullptr, &plan));
        if (plan.workspace_size > workspace_size) {
          return absl::FailedPreconditionError(absl::StrCat(
              "hipDNN graph '", spec.name(), "' (engine ", plan.engine_name,
              ") now needs a workspace of ", plan.workspace_size,
              " bytes, but ", workspace_size,
              " bytes were reserved when it was compiled. Recompile the "
              "program."));
        }
        graphs_loaded_.fetch_add(1, std::memory_order_relaxed);
        return std::make_unique<HipDnnNormRunner>(this, std::move(built),
                                                  std::move(plan));
      });
}

}  // namespace

bool IsHipDnnCompiledIn() { return true; }

absl::StatusOr<std::unique_ptr<HipDnn>> CreateHipDnn(StreamExecutor* executor) {
  if (executor == nullptr) {
    return absl::InvalidArgumentError("hipDNN needs a StreamExecutor.");
  }
  return std::make_unique<HipDnnImpl>(executor);
}

}  // namespace gpu
}  // namespace stream_executor
