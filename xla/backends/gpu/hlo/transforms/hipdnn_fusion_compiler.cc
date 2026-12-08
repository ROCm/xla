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

// The counterpart of cudnn_fusion_compiler.cc for hipDNN, the graph library of
// ROCm, on hipDNN's native C++ frontend. That frontend has the names of the
// cuDNN frontend, so this file keeps the structure, the names and the order of
// the cuDNN file, for the two to be read side by side. A comment that starts
// with "hipDNN:" marks a place where hipDNN makes this file differ, and says
// why.
//
// hipDNN: of the fusions that the cuDNN file compiles, this file compiles those
// with a convolution. hipDNN runs no GEMM, ragged-dot or other fusion of XLA,
// so the code for those has no counterpart here.
//
// hipDNN: the frontend can throw, and XLA is built without exceptions. Every
// expression that calls into the frontend, the ones that build a graph
// included, is therefore wrapped in a macro of hipdnn_frontend_helpers.h, which
// returns what was thrown as a status.

#include "xla/backends/gpu/hlo/transforms/hipdnn_fusion_compiler.h"

// The C library defines major() and minor() as macros in <sys/types.h> before
// glibc 2.28, and the hipDNN frontend has a struct with members of these names.
#include <sys/types.h>
#undef major
#undef minor

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "hipdnn_frontend.hpp"
#include "xla/backends/gpu/hlo/transforms/compiled_cudnn_graph_cache.h"
#include "xla/backends/gpu/hlo/transforms/cudnn_fusion_utils.h"
#include "xla/backends/gpu/hlo/transforms/hipdnn_fusion_utils.h"
#include "xla/backends/gpu/hlo/utils/conv_utils.h"
#include "xla/codegen/emitters/computation_fingerprint.h"
#include "xla/comparison_util.h"
#include "xla/hlo/ir/dfs_hlo_visitor_with_default.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/primitive_util.h"
#include "xla/service/dump.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/cudnn_support_utils.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/service/gpu/stream_executor_util.h"
#include "xla/service/hlo.pb.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/cuda/cudnn_frontend_helpers.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/engine_options.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/rocm/hip_dnn.h"
#include "xla/stream_executor/rocm/hipdnn_frontend_helpers.h"
#include "xla/stream_executor/rocm/rocm_platform_id.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/protobuf/dnn.pb.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/tensor_float_32_utils.h"

namespace xla {
namespace gpu {

namespace {

namespace fe = hipdnn_frontend;
namespace graph = fe::graph;

inline std::optional<fe::PointwiseMode_t> GetElementwiseMode(
    const HloInstruction& instruction) {
  const HloOpcode opcode = instruction.opcode();
  using m = fe::PointwiseMode_t;
  switch (opcode) {
    case HloOpcode::kAbs:
      return m::ABS;
    case HloOpcode::kAdd:
      return m::ADD;
    case HloOpcode::kCeil:
      return m::CEIL;
    case HloOpcode::kCompare:
      switch (instruction.comparison_direction()) {
        case Comparison::Direction::kEq:
          return m::CMP_EQ;
        case Comparison::Direction::kNe:
          return m::CMP_NEQ;
        case Comparison::Direction::kGe:
          return m::CMP_GE;
        case Comparison::Direction::kGt:
          return m::CMP_GT;
        case Comparison::Direction::kLe:
          return m::CMP_LE;
        case Comparison::Direction::kLt:
          return m::CMP_LT;
      }
      break;
    // hipDNN: the cuDNN file keeps the conversion of a floating point type to
    // s8 out of a fusion without a convolution. Every fusion that this file
    // compiles has one.
    case HloOpcode::kConvert:
      return m::IDENTITY;
    case HloOpcode::kCos:
      return m::COS;
    case HloOpcode::kDivide:
      return m::DIV;
    case HloOpcode::kExp:
      return m::EXP;
    case HloOpcode::kFloor:
      return m::FLOOR;
    case HloOpcode::kLog:
      return m::LOG;
    case HloOpcode::kMaximum:
      return m::MAX;
    case HloOpcode::kMinimum:
      return m::MIN;
    case HloOpcode::kMultiply:
      return m::MUL;
    case HloOpcode::kNegate:
      return m::NEG;
    case HloOpcode::kNot:
      // Skip bitwise not
      if (instruction.shape().element_type() == PRED) {
        return m::LOGICAL_NOT;
      }
      return std::nullopt;
    case HloOpcode::kOr:
      // Skip bitwise or
      if (instruction.shape().element_type() == PRED) {
        return m::LOGICAL_OR;
      }
      return std::nullopt;
    case HloOpcode::kAnd:
      // Skip bitwise and
      if (instruction.shape().element_type() == PRED) {
        return m::LOGICAL_AND;
      }
      return std::nullopt;
    case HloOpcode::kPower:
      return m::POW;
    case HloOpcode::kRsqrt:
      return m::RSQRT;
    // hipDNN: no guard for the version of the library, here and below. hipDNN
    // has no version macro to guard with, and the frontend that XLA is built
    // with has everything that this file uses: its version is checked when XLA
    // is configured.
    case HloOpcode::kSelect:
      return m::BINARY_SELECT;
    case HloOpcode::kSin:
      return m::SIN;
    case HloOpcode::kSqrt:
      return m::SQRT;
    case HloOpcode::kSubtract:
      return m::SUB;
    case HloOpcode::kTan:
      return m::TAN;
    case HloOpcode::kTanh:
      return m::TANH_FWD;
    default:
      return std::nullopt;
  }
}

inline std::optional<fe::DataType_t> ToHipDnnDataType(
    const PrimitiveType type) {
  // Supported types must exist in hipDNN frontend DataType_t
  // (see hipdnn_frontend/Types.hpp).
  using t = fe::DataType_t;
  switch (type) {
    case PrimitiveType::F64:
      return t::DOUBLE;
    case PrimitiveType::F32:
      return t::FLOAT;
    case PrimitiveType::F16:
      return t::HALF;
    case PrimitiveType::BF16:
      return t::BFLOAT16;
    case PrimitiveType::S32:
      return t::INT32;
    case PrimitiveType::S64:
      return t::INT64;
    case PrimitiveType::S4:
      return t::INT4;
    case PrimitiveType::S8:
      return t::INT8;
    case PrimitiveType::PRED:
      return t::INT8;
    case PrimitiveType::F8E5M2:
      return t::FP8_E5M2;
    case PrimitiveType::F8E4M3FN:
      return t::FP8_E4M3;
    case PrimitiveType::F8E8M0FNU:
      return t::FP8_E8M0;
    case PrimitiveType::F4E2M1FN:
      return t::FP4_E2M1;
    default:
      return std::nullopt;
  }
}

// Returns the element type that should drive the hipDNN compute_data_type for
// an elementwise op. For kCompare the output is PRED but arithmetic is in the
// input type, so use the first operand's type instead.
PrimitiveType ComputeElementType(const HloInstruction& hlo) {
  if (hlo.opcode() == HloOpcode::kCompare && !hlo.operands().empty()) {
    return hlo.operand(0)->shape().element_type();
  }
  return hlo.shape().element_type();
}

inline std::optional<fe::DataType_t> GetComputeDataType(
    const PrimitiveType type) {
  fe::DataType_t compute_dtype = fe::DataType_t::FLOAT;
  if (type == F64) {
    compute_dtype = fe::DataType_t::DOUBLE;
  } else if (type == S64) {
    compute_dtype = fe::DataType_t::INT64;
  } else if (primitive_util::IsIntegralType(type)) {
    compute_dtype = fe::DataType_t::INT32;
  }
  return compute_dtype;
}

class ConvDimensionAdapter {
  explicit ConvDimensionAdapter(const HloInstruction& conv,
                                ConvolutionKind convolution_kind,
                                ConvolutionDimensionNumbers dums)
      : conv_(conv), convolution_kind_(convolution_kind), dums_(dums) {}

 public:
  const HloInstruction& conv_;
  ConvolutionKind convolution_kind_;

  static absl::StatusOr<std::optional<ConvDimensionAdapter>> Create(
      const HloFusionInstruction& fusion, const HloComputation& computation) {
    const HloInstruction* maybe_conv = hlo_query::GetFirstInstructionWithOpcode(
        computation, HloOpcode::kConvolution);
    if (maybe_conv == nullptr) {
      VLOG(3) << "Not a Conv fusion.";
      return std::nullopt;
    }
    ConvolutionKind convolution_kind =
        DynCast<HloConvolutionInstruction>(maybe_conv)->convolution_kind();
    if (convolution_kind == CONVOLUTION_KIND_UNSET) {
      LOG(ERROR) << "Conv kind is not set.";
      return std::nullopt;
    }

    ConvolutionDimensionNumbers dnums_for_layout =
        RestoreDimNumber(DynCast<HloConvolutionInstruction>(maybe_conv));

    // make sure input/kernel/output has the same layout
    TF_RET_CHECK(dnums_for_layout.input_batch_dimension() ==
                     dnums_for_layout.kernel_output_feature_dimension() &&
                 dnums_for_layout.kernel_output_feature_dimension() ==
                     dnums_for_layout.output_batch_dimension());
    TF_RET_CHECK(dnums_for_layout.input_feature_dimension() ==
                     dnums_for_layout.kernel_input_feature_dimension() &&
                 dnums_for_layout.kernel_input_feature_dimension() ==
                     dnums_for_layout.output_feature_dimension());
    for (auto i = 0; i < dnums_for_layout.input_spatial_dimensions_size();
         ++i) {
      TF_RET_CHECK(dnums_for_layout.input_spatial_dimensions(i) ==
                       dnums_for_layout.kernel_spatial_dimensions(i) &&
                   dnums_for_layout.kernel_spatial_dimensions(i) ==
                       dnums_for_layout.output_spatial_dimensions(i));
    }
    return ConvDimensionAdapter{*maybe_conv, convolution_kind,
                                dnums_for_layout};
  }

  int64_t HloDimToHipDnnDim(int64_t hlo_dim) const {
    if (hlo_dim == dums_.output_batch_dimension()) {
      return 0;  // Batch (N)
    }
    if (hlo_dim == dums_.output_feature_dimension()) {
      return 1;  // Feature / Channel (C)
    }
    int64_t dummy_spatial_dims =
        std::max<int64_t>(0, 2 - dums_.output_spatial_dimensions_size());
    for (int i = 0; i < dums_.output_spatial_dimensions_size(); ++i) {
      if (hlo_dim == dums_.output_spatial_dimensions(i)) {
        return 2 + dummy_spatial_dims + i;  // Spatial dimensions (H, W, ...)
      }
    }
    return -1;
  }

  const HloInstruction* get_broadcast_user(const HloInstruction* hlo) {
    // Trace through single-user chains that preserve the 1D dimensions
    // (e.g. hlo -> elementwise -> ... -> broadcast).
    const HloInstruction* current = hlo;
    while (current->user_count() == 1) {
      const HloInstruction* user = current->users()[0];
      if (user->IsElementwise() &&
          ShapeUtil::SameDimensions(user->shape(), hlo->shape())) {
        current = user;
        continue;
      }
      break;
    }

    auto all_users_are_broadcast =
        !current->users().empty() &&
        absl::c_all_of(current->users(), [](const HloInstruction* u) {
          return u->opcode() == HloOpcode::kBroadcast;
        });
    if (all_users_are_broadcast) {
      return current->users()[0];
    }

    return nullptr;
  };

  // hipDNN: returns the strides of a packed tensor that has the dimensions
  // `sizes`, given in the order of hipDNN (N, C, spatial dimensions), and the
  // layout of the result of the convolution. A dummy spatial dimension is the
  // next more major dimension after the first spatial dimension, where
  // DimensionsAndStrides() below puts it.
  std::vector<int64_t> PackedStrides(const std::vector<int64_t>& sizes) const {
    const Shape& shape = conv_.shape();
    const Layout layout = shape.has_layout()
                              ? shape.layout()
                              : LayoutUtil::GetDefaultLayoutForShape(shape);
    const int64_t dummy_spatial_dims =
        std::max<int64_t>(0, 2 - dums_.output_spatial_dimensions_size());
    std::vector<int64_t> strides(sizes.size(), 1);
    int64_t accumulator = 1;
    for (const int64_t hlo_dim : layout.minor_to_major()) {
      const int64_t hipdnn_dim = HloDimToHipDnnDim(hlo_dim);
      strides[hipdnn_dim] = accumulator;
      accumulator *= sizes[hipdnn_dim];
      if (dummy_spatial_dims > 0 &&
          hlo_dim == dums_.output_spatial_dimensions(0)) {
        for (int64_t i = 0; i < dummy_spatial_dims; ++i) {
          strides[2 + i] = accumulator;
          accumulator *= sizes[2 + i];
        }
      }
    }
    return strides;
  }

  std::optional<CudnnTensorLayout> DimensionsAndStrides(
      const HloInstruction& hlo) {
    int64_t spatial_dims =
        std::max<int64_t>(2, dums_.input_spatial_dimensions_size());
    int64_t hipdnn_rank = spatial_dims + 2;

    if (ShapeUtil::IsScalar(hlo.shape())) {
      CudnnTensorLayout result;
      result.sizes = std::vector<int64_t>(hipdnn_rank, 1);
      result.strides = std::vector<int64_t>(hipdnn_rank, 1);
      return result;
    }

    int64_t conv_hlo_rank = dums_.input_spatial_dimensions_size() + 2;
    if (hlo.shape().dimensions().size() < conv_hlo_rank) {
      CudnnTensorLayout result;
      result.sizes = std::vector<int64_t>(hipdnn_rank, 1);

      // hipDNN: a tensor that is broadcast, which in a hipDNN fusion is the
      // bias, gets the strides of a packed tensor of its dimensions in the
      // layout of the convolution, as any other tensor does. The MIOpen
      // engines of hipDNN decline a tensor with a stride of 0, which is what
      // the cuDNN file gives the dimensions that are broadcast along.

      // If the parameter is consumed by a broadcast, map its dimensions to the
      // corresponding hipDNN canonical axes (N, C, spatial...).
      if (const HloInstruction* broadcast = get_broadcast_user(&hlo)) {
        const auto& bcast_dims = broadcast->dimensions();
        for (int i = 0; i < bcast_dims.size(); ++i) {
          int64_t hipdnn_dim = HloDimToHipDnnDim(bcast_dims[i]);
          if (hipdnn_dim >= 0 && hipdnn_dim < hipdnn_rank) {
            result.sizes[hipdnn_dim] = hlo.shape().dimensions(i);
          }
        }
        result.strides = PackedStrides(result.sizes);
        return result;
      }

      // Fallback for un-broadcasted 1D parameters: assume channel bias [1, C,
      // 1, 1].
      if (hlo.shape().dimensions().size() == 1) {
        result.sizes[1] = hlo.shape().dimensions(0);
        result.strides = PackedStrides(result.sizes);
        return result;
      }

      return std::nullopt;
    }
    // Placeholder FP32 data type here, it is not used.
    auto desc = se::dnn::TensorDescriptor::For(
        se::dnn::DataType::kFloat, hlo.shape().dimensions(),
        hlo.shape().layout().minor_to_major());
    // Logical layout and physical layout should be the same after layout
    // assignment.
    std::vector<int64_t> logical_dims = desc.dimensions();
    std::vector<int64_t> logical_strides = desc.GetLogicalStrides();
    // We shouldn't need to know if this hlo is LHS, RHS or Output,
    // they should have same layout after layout assignment. Use input dums
    // here.
    CudnnTensorLayout result;
    result.sizes.push_back(logical_dims[dums_.input_batch_dimension()]);
    result.sizes.push_back(logical_dims[dums_.input_feature_dimension()]);
    result.strides.push_back(logical_strides[dums_.input_batch_dimension()]);
    result.strides.push_back(logical_strides[dums_.input_feature_dimension()]);
    // hipDNN frontend expects tensor rank to be at least 4 (2 spatial dims).
    // Prepend dummy spatial dimensions (e.g. H=1 for 1D convs) so 1D convs
    // are represented as (N, C, 1, W).
    while (result.sizes.size() + dums_.input_spatial_dimensions_size() < 4) {
      result.sizes.push_back(1);
      int64_t dummy_stride = 1;
      if (dums_.input_spatial_dimensions_size() > 0) {
        // hipDNN: the dummy dimension gets the stride that it has in a packed
        // tensor, which is the stride of the first spatial dimension times its
        // size. The cuDNN file gives it the stride of that dimension, which
        // addresses the same memory. The MIOpen engines of hipDNN tell the
        // layout of a tensor by its strides, those of dimensions of size 1
        // included, and decline the others for a backward convolution and for
        // a result that an activation computes.
        dummy_stride = logical_strides[dums_.input_spatial_dimensions(0)] *
                       logical_dims[dums_.input_spatial_dimensions(0)];
      }
      result.strides.push_back(dummy_stride);
    }
    for (auto i = 0; i < dums_.input_spatial_dimensions_size(); ++i) {
      result.sizes.push_back(logical_dims[dums_.input_spatial_dimensions(i)]);
      result.strides.push_back(
          logical_strides[dums_.input_spatial_dimensions(i)]);
    }
    return result;
  }

 private:
  ConvolutionDimensionNumbers dums_;
};

// hipDNN: the tensor of a constant gets its dimensions always, as it does in a
// fusion with a GEMM or a convolution in the cuDNN file: every fusion that
// this file compiles has a convolution.
template <PrimitiveType XlaT, typename T>
absl::StatusOr<std::shared_ptr<graph::Tensor_attributes>> LiteralToHipDnnTensor(
    const HloInstruction& hlo, graph::Graph& graph, int64_t rank) {
  using NativeT = typename primitive_util::PrimitiveTypeToNative<XlaT>::type;
  const NativeT native_value = hlo.literal().GetFirstElement<NativeT>();
  T value;
  if constexpr (std::is_same_v<T, fe::half> ||
                std::is_same_v<T, fe::bfloat16>) {
    // hipDNN: the 16-bit floating point types of the frontend are constructed
    // from a float, which has every value of them.
    value = T(static_cast<float>(native_value));
  } else {
    value = T(native_value);
  }
  std::shared_ptr<graph::Tensor_attributes> tensor;
  RETURN_IF_HIPDNN_FRONTEND_ERROR(tensor = graph.tensor(value));
  RETURN_IF_HIPDNN_FRONTEND_ERROR(
      tensor->set_dim(std::vector<int64_t>(rank, 1))
          .set_stride(std::vector<int64_t>(rank, 1)));
  RETURN_IF_HIPDNN_FRONTEND_ERROR(tensor->set_name(std::string(hlo.name())));
  return tensor;
}

absl::StatusOr<std::shared_ptr<graph::Tensor_attributes>>
HandleConstantHloToHipDnnGraph(const HloInstruction& hlo, graph::Graph& graph,
                               int64_t rank = 3) {
  CHECK(hlo.IsConstant()) << "HLO is not a constant: " << hlo.ToShortString();
  // Support scalar and single-element constants (e.g. s32[1], f32[1,1]).
  if (ShapeUtil::ElementsIn(hlo.shape()) != 1) {
    return absl::UnimplementedError(
        absl::StrCat("Currently only support fusing scalar in the graph, got: ",
                     hlo.ToString()));
  }
  PrimitiveType constant_type = hlo.shape().element_type();
  switch (constant_type) {
    // hipDNN: the frontend has types of its own for the 16-bit floating point
    // values, where the cuDNN frontend uses those of CUDA.
    case F16:
      return LiteralToHipDnnTensor<F16, fe::half>(hlo, graph, rank);
    case BF16:
      return LiteralToHipDnnTensor<BF16, fe::bfloat16>(hlo, graph, rank);
    case F32:
      return LiteralToHipDnnTensor<F32, float>(hlo, graph, rank);
    case F64:
      return LiteralToHipDnnTensor<F64, double>(hlo, graph, rank);
    case S32:
      return LiteralToHipDnnTensor<S32, int32_t>(hlo, graph, rank);
    // hipDNN: no S8. The frontend has no constants of that type, and hipDNN
    // runs no integer convolution, for which the cuDNN file has them.
    default:
      return absl::UnimplementedError(absl::StrCat(
          "Unsupported constant type: ", PrimitiveType_Name(constant_type),
          " in instruction: ", hlo.ToString()));
  }
}

// hipDNN: returns an error if an operand of `hlo` is a constant or the
// broadcast of one. The MIOpen engines of hipDNN decline every graph in which
// an operation reads a constant: for hipDNN that is a tensor that is passed by
// value, which they do not take. The only operations of a hipDNN fusion that
// have a constant operand are a ReLU and a clamp, which are lowered below to an
// operation without one. hipDNN does not say why it declines a graph, so say
// it here.
absl::Status CheckNoConstantOperand(const HloInstruction& hlo) {
  for (const HloInstruction* operand : hlo.operands()) {
    if (operand->opcode() == HloOpcode::kBroadcast) {
      operand = operand->operand(0);
    }
    if (operand->IsConstant()) {
      return absl::UnimplementedError(absl::StrCat(
          "hipDNN does not run an operation with a constant operand, other "
          "than a ReLU or a clamp of a convolution: ",
          hlo.ToString()));
    }
  }
  return absl::OkStatus();
}

// hipDNN: a clamp is a single RELU_FWD operation that clips at the bounds,
// which are attributes of it. The cuDNN file lowers a clamp to a MAX and a MIN
// with the bounds as constant operands. The MIOpen engines of hipDNN run
// neither of the two operations, and no operation that reads a constant.
//
// hipDNN clips at `upper` first: for an input below `lower` its result is
// `lower`, where XLA's is `upper` if the bounds are not ordered. The clamp of
// `epilogue`, the only one that this lowers, has ordered bounds.
absl::StatusOr<std::shared_ptr<graph::Tensor_attributes>>
HandleClampToHipDnnGraph(
    const HloInstruction& hlo, graph::Graph& graph,
    absl::flat_hash_map<const HloInstruction*,
                        std::shared_ptr<graph::Tensor_attributes>>
        hlo_to_hipdnn,
    fe::DataType_t compute_dtype,
    const std::optional<HipDnnConvEpilogue>& epilogue) {
  CHECK(hlo.opcode() == HloOpcode::kClamp)
      << "HLO is not a clamp: " << hlo.ToShortString();
  CHECK(hlo.operands().size() == 3)
      << "Clamp requires to have 3 operands: " << hlo.ToShortString();
  if (!epilogue.has_value() || epilogue->activation != &hlo ||
      !epilogue->clamp_bounds.has_value()) {
    return absl::UnimplementedError(absl::StrCat(
        "hipDNN runs a clamp only as the activation of a forward convolution, "
        "with constant bounds of which the lower one is not above the upper "
        "one: ",
        hlo.ToString()));
  }
  std::shared_ptr<graph::Tensor_attributes> result;
  RETURN_IF_HIPDNN_FRONTEND_ERROR(
      result = graph.pointwise(
          hlo_to_hipdnn[hlo.operand(1)],
          graph::Pointwise_attributes()
              .set_mode(fe::PointwiseMode_t::RELU_FWD)
              .set_relu_lower_clip(epilogue->clamp_bounds->lower)
              .set_relu_upper_clip(epilogue->clamp_bounds->upper)
              .set_compute_data_type(compute_dtype)));
  return result;
}

// Use RELU instead of max for max(x,0), which the MIOpen engines of hipDNN run
// with a convolution.
absl::StatusOr<std::shared_ptr<graph::Tensor_attributes>>
HandleMaximumToHipDnnGraph(
    const HloInstruction& hlo, graph::Graph& graph,
    absl::flat_hash_map<const HloInstruction*,
                        std::shared_ptr<graph::Tensor_attributes>>
        hlo_to_hipdnn,
    fe::DataType_t compute_dtype) {
  CHECK(hlo.opcode() == HloOpcode::kMaximum)
      << "HLO is not a Maximum operation: " << hlo.ToShortString();

  auto is_zero = [](const HloInstruction* h) {
    if (h->opcode() == HloOpcode::kBroadcast) {
      h = h->operand(0);
    }
    return h->IsConstant() && h->literal().IsAll(0);
  };

  const HloInstruction* lhs = hlo.operand(0);
  const HloInstruction* rhs = hlo.operand(1);
  const bool lhs_is_zero = is_zero(lhs);
  const bool rhs_is_zero = is_zero(rhs);
  std::shared_ptr<graph::Tensor_attributes> result;
  // hipDNN: no MAX for an integer type as in the cuDNN file, which has it for
  // int8 convolutions. hipDNN runs no integer convolution.
  // If both operands are non-zero, max is not equivalent to RELU_FWD.
  if (!lhs_is_zero && !rhs_is_zero) {
    ABSL_RETURN_IF_ERROR(CheckNoConstantOperand(hlo));
    const auto max_attrs = graph::Pointwise_attributes()
                               .set_mode(fe::PointwiseMode_t::MAX)
                               .set_compute_data_type(compute_dtype);
    RETURN_IF_HIPDNN_FRONTEND_ERROR(
        result =
            graph.pointwise(hlo_to_hipdnn[lhs], hlo_to_hipdnn[rhs], max_attrs));
    return result;
  }

  RETURN_IF_HIPDNN_FRONTEND_ERROR(
      result = graph.pointwise(hlo_to_hipdnn.at(lhs_is_zero ? rhs : lhs),
                               graph::Pointwise_attributes()
                                   .set_mode(fe::PointwiseMode_t::RELU_FWD)
                                   .set_compute_data_type(compute_dtype)));
  return result;
}

// Traverses fusion computations and creates hipDNN graphs out of them.
//
// hipDNN: hipDNN has to be loaded before the first call of this function in a
// process, see se::gpu::CheckHipDnnAvailable().
absl::StatusOr<se::gpu::HipDnnGraph> HloFusionToHipDnnGraph(
    const HloFusionInstruction& fusion) {
  const HloComputation& computation = *fusion.fused_instructions_computation();
  VLOG(5) << fusion.ToString();
  VLOG(5) << computation.ToString();
  // hipDNN: constructing a graph calls into the frontend as well.
  std::optional<graph::Graph> graph_storage;
  RETURN_IF_HIPDNN_FRONTEND_ERROR(graph_storage.emplace());
  graph::Graph& graph = *graph_storage;
  // hipDNN: the intermediate data type is the type of a tensor of the graph
  // for which none is set. Every tensor below gets one.
  RETURN_IF_HIPDNN_FRONTEND_ERROR(
      graph.set_intermediate_data_type(fe::DataType_t::FLOAT));

  std::vector<HloInstruction*> instructions =
      computation.MakeInstructionPostOrder();
  absl::flat_hash_map<const HloInstruction*,
                      std::shared_ptr<graph::Tensor_attributes>>
      hlo_to_hipdnn;
  ABSL_ASSIGN_OR_RETURN(std::optional<ConvDimensionAdapter> conv_adapter,
                        ConvDimensionAdapter::Create(fusion, computation));
  // hipDNN: the only graphs that hipDNN runs for XLA are those of
  // convolutions.
  if (!conv_adapter.has_value()) {
    return absl::UnimplementedError(absl::StrCat(
        "hipDNN fusions without a convolution that has a kind are not "
        "supported: ",
        fusion.ToString()));
  }
  // hipDNN: the bias and the activation of the fusion, if they are what hipDNN
  // runs in one graph with its forward convolution. The MIOpen engines of
  // hipDNN take the graph of the three in one form only, see below.
  const std::optional<HipDnnConvEpilogue> epilogue =
      MatchHipDnnConvEpilogue(conv_adapter->conv_);

  auto add_parameter = [&](const HloInstruction& parameter,
                           const CudnnTensorLayout& dims) -> absl::Status {
    const std::optional<fe::DataType_t> data_type =
        ToHipDnnDataType(parameter.shape().element_type());
    if (!data_type.has_value()) {
      return absl::UnimplementedError(
          absl::StrCat("Unsupported data type: ",
                       PrimitiveType_Name(parameter.shape().element_type()),
                       " for parameter: ", parameter.ToString()));
    }
    RETURN_IF_HIPDNN_FRONTEND_ERROR(
        hlo_to_hipdnn[&parameter] =
            graph.tensor(graph::Tensor_attributes()
                             .set_dim(dims.sizes)
                             .set_stride(dims.strides)
                             .set_data_type(*data_type)
                             .set_name(std::string(parameter.name()))
                             .set_uid(se::gpu::CuDnnTensorUID(
                                 parameter.parameter_number()))));
    // hipDNN: no slice of a parameter. Only the layouts of GEMM fusions have
    // one.
    return absl::OkStatus();
  };

  for (const HloInstruction* parameter : computation.parameter_instructions()) {
    // for now, we assume all parameters have same layout even if they are not
    // inputs to conv, for example, bias add after conv.
    const std::optional<CudnnTensorLayout> dims =
        conv_adapter->DimensionsAndStrides(*parameter);
    VLOG(3) << "parameter: " << parameter->ToString() << "\n";
    if (!dims.has_value()) {
      return absl::UnimplementedError(absl::StrCat(
          "Unsupported dimensions for parameter: ", parameter->ToString()));
    }
    ABSL_RETURN_IF_ERROR(add_parameter(*parameter, *dims));
  }

  // hipDNN: of the instructions that the cuDNN file lowers, the loop lowers
  // those that a fusion of a convolution can consist of on ROCm: parameters,
  // the convolution, constants, broadcasts, elementwise operations and the
  // allocation of the workspace. In particular no convert of an operand of
  // the convolution is consumed: hipDNN convolves tensors of one type.
  for (const HloInstruction* hlo : instructions) {
    VLOG(5) << hlo->ToShortString();
    auto operand = [&hlo_to_hipdnn, &hlo](int i) {
      return hlo_to_hipdnn[hlo->operand(i)];
    };

    if (HloPredicateIsOp<HloOpcode::kParameter>(hlo)) {
      CHECK(hlo_to_hipdnn.contains(hlo));
      continue;
    }

    if (HloPredicateIsOp<HloOpcode::kCustomCall>(hlo)) {
      if (hlo->user_count() != 1 ||
          !IsWorkspaceAllocationRoot(*hlo->users()[0])) {
        return absl::UnimplementedError(
            absl::StrCat("Custom calls are only expected to be used for "
                         "workspace allocation, got: ",
                         hlo->ToString()));
      }
      continue;
    }

    if (HloPredicateIsOp<HloOpcode::kTuple>(hlo)) {
      if (!IsWorkspaceAllocationRoot(*hlo)) {
        return absl::UnimplementedError(
            absl::StrCat("Tuples are only expected at outputs for workspace "
                         "allocation, got: ",
                         hlo->ToString()));
      }
      continue;
    } else if (HloPredicateIsOp<HloOpcode::kConstant>(hlo)) {
      const Shape& root_shape = computation.root_instruction()->shape();
      const Shape& output_shape =
          root_shape.IsTuple() ? root_shape.tuple_shapes(0) : root_shape;
      int64_t rank = std::max<int64_t>(3, output_shape.dimensions().size());
      ABSL_ASSIGN_OR_RETURN(hlo_to_hipdnn[hlo],
                            HandleConstantHloToHipDnnGraph(*hlo, graph, rank));
    } else if (HloPredicateIsOp<HloOpcode::kBroadcast>(hlo)) {
      if (HloPredicateIsOp<HloOpcode::kConstant>(hlo->operand(0))) {
        ABSL_ASSIGN_OR_RETURN(hlo_to_hipdnn[hlo],
                              HandleConstantHloToHipDnnGraph(
                                  *hlo->operand(0), graph,
                                  /*rank=*/hlo->shape().dimensions().size()));
      } else {
        hlo_to_hipdnn[hlo] = operand(0);
      }
    } else if (hlo->IsElementwise()) {
      const PrimitiveType compute_element_type = ComputeElementType(*hlo);
      std::optional<fe::DataType_t> compute_dtype =
          GetComputeDataType(compute_element_type);
      // hipDNN: the addition of the bias computes in the type of its tensors.
      // The MIOpen engines of hipDNN decline a bias that is added in another
      // type, which for the 16-bit types is what GetComputeDataType() gives.
      // The convolution and the activation have to compute in FLOAT, which is
      // what it gives for the types that hipDNN convolves.
      if (HloPredicateIsOp<HloOpcode::kAdd>(hlo)) {
        compute_dtype = ToHipDnnDataType(compute_element_type);
      }
      if (!compute_dtype.has_value()) {
        return absl::UnimplementedError(
            absl::StrCat("Unsupported compute data type for: ",
                         PrimitiveType_Name(hlo->shape().element_type()),
                         " in instruction: ", hlo->ToString()));
      }
      // hipDNN: no case for kExpm1. The cuDNN file lowers it to an operation
      // with a constant operand, see CheckNoConstantOperand().
      if (HloPredicateIsOp<HloOpcode::kClamp>(hlo)) {
        ABSL_ASSIGN_OR_RETURN(
            hlo_to_hipdnn[hlo],
            HandleClampToHipDnnGraph(*hlo, graph, hlo_to_hipdnn,
                                     compute_dtype.value(), epilogue));
      } else if (HloPredicateIsOp<HloOpcode::kMaximum>(hlo)) {
        ABSL_ASSIGN_OR_RETURN(
            hlo_to_hipdnn[hlo],
            HandleMaximumToHipDnnGraph(*hlo, graph, hlo_to_hipdnn,
                                       compute_dtype.value()));
      } else {
        const auto mode = GetElementwiseMode(*hlo);
        if (!mode.has_value()) {
          return absl::UnimplementedError(absl::StrCat(
              "Unsupported elementwise operation: ", hlo->ToString()));
        }
        ABSL_RETURN_IF_ERROR(CheckNoConstantOperand(*hlo));
        const auto attrs = graph::Pointwise_attributes()
                               .set_mode(mode.value())
                               .set_compute_data_type(compute_dtype.value());
        if (hlo->operand_count() == 1) {
          RETURN_IF_HIPDNN_FRONTEND_ERROR(
              hlo_to_hipdnn[hlo] = graph.pointwise(operand(0), attrs));
        } else if (hlo->operand_count() == 2) {
          RETURN_IF_HIPDNN_FRONTEND_ERROR(hlo_to_hipdnn[hlo] = graph.pointwise(
                                              operand(0), operand(1), attrs));
        } else if (hlo->operand_count() == 3) {
          if (HloPredicateIsNotOp<HloOpcode::kSelect>(hlo)) {
            return absl::UnimplementedError(absl::StrCat(
                "Unexpected ternary operation: ", hlo->ToString()));
          }
          // Operand order for select differs between HLO and hipDNN.
          RETURN_IF_HIPDNN_FRONTEND_ERROR(
              hlo_to_hipdnn[hlo] =
                  graph.pointwise(operand(1), operand(2), operand(0), attrs));
        } else {
          return absl::UnimplementedError(absl::StrCat(
              "Unimplemented elementwise operation: ", hlo->ToString()));
        }
      }
    } else if (HloPredicateIsOp<HloOpcode::kConvolution>(hlo)) {
      // translate conv windows to hipDNN conv attr
      std::optional<Window> window_opt =
          RestoreWindow(DynCast<HloConvolutionInstruction>(hlo));
      CHECK(window_opt.has_value());
      Window window = window_opt.value();
      int64_t dims_size = window.dimensions_size();
      std::vector<int64_t> pre_padding, post_padding, stride, dilation;
      pre_padding.reserve(dims_size);
      post_padding.reserve(dims_size);
      stride.reserve(dims_size);
      dilation.reserve(dims_size);
      bool dims_reversed =
          dims_size > 0 && window.dimensions(0).window_reversal();
      for (int64_t i = 0; i < window.dimensions_size(); ++i) {
        const auto& dim = window.dimensions(i);
        if (dim.window_reversal() != dims_reversed) {
          return absl::UnimplementedError(absl::StrCat(
              "hipDNN fusion does not support mixed window reversal: ",
              hlo->ToString()));
        }
        // hipDNN: its engines run a convolution only if its padding is the
        // same on both sides and not negative, and they have no base dilation.
        // ConvPaddingLegalization gives every convolution with a kind such a
        // window. A convolution that has another one here was not legalized,
        // or a later pass has changed it. hipDNN would decline it without
        // saying why.
        if (dim.padding_low() != dim.padding_high() || dim.padding_low() < 0 ||
            dim.base_dilation() != 1) {
          return absl::InternalError(absl::StrCat(
              "hipDNN needs a convolution with symmetric, non-negative padding "
              "and without base dilation, but spatial dimension ",
              i, " of the convolution has padding ", dim.padding_low(), "_",
              dim.padding_high(), " and base dilation ", dim.base_dilation(),
              ": ", hlo->ToString()));
        }
        pre_padding.push_back(dim.padding_low());
        post_padding.push_back(dim.padding_high());
        stride.push_back(dim.stride());
        dilation.push_back(dim.window_dilation());
      }
      // hipDNN frontend expects at least 2 spatial dimensions for conv
      // operations. Prepend dummy spatial dimensions (e.g. H=1 for 1D convs)
      // so 1D convs are represented as (N, C, 1, W).
      while (pre_padding.size() < 2) {
        pre_padding.insert(pre_padding.begin(), 0);
        post_padding.insert(post_padding.begin(), 0);
        stride.insert(stride.begin(), 1);
        dilation.insert(dilation.begin(), 1);
      }
      const auto compute_dtype =
          GetComputeDataType(hlo->shape().element_type());
      if (!compute_dtype.has_value()) {
        return absl::UnimplementedError(
            absl::StrCat("Unsupported compute data type for: ",
                         PrimitiveType_Name(hlo->shape().element_type()),
                         " in instruction: ", hlo->ToString()));
      }

      // lower to different conv based on convolution_kind set in cudnn fusion
      // backend config
      auto set_conv_attr = [&](auto conv_attr) {
        auto math_mode = dims_reversed
                             ? fe::ConvolutionMode_t::CONVOLUTION
                             : fe::ConvolutionMode_t::CROSS_CORRELATION;
        return conv_attr.set_pre_padding(pre_padding)
            .set_post_padding(post_padding)
            .set_stride(stride)
            .set_dilation(dilation)
            .set_convolution_mode(math_mode)
            .set_compute_data_type(compute_dtype.value());
      };
      if (conv_adapter->convolution_kind_ == CONVOLUTION_KIND_FPROP) {
        RETURN_IF_HIPDNN_FRONTEND_ERROR(
            hlo_to_hipdnn[hlo] = graph.conv_fprop(
                operand(0), operand(1),
                set_conv_attr(graph::Conv_fprop_attributes())));
      } else if (conv_adapter->convolution_kind_ == CONVOLUTION_KIND_DGRAD) {
        RETURN_IF_HIPDNN_FRONTEND_ERROR(
            hlo_to_hipdnn[hlo] = graph.conv_dgrad(
                operand(0), operand(1),
                set_conv_attr(graph::Conv_dgrad_attributes())));
      } else if (conv_adapter->convolution_kind_ == CONVOLUTION_KIND_WGRAD) {
        // hipDNN frontend accepts operand in the order of dout, input, but xla
        // uses reverse order
        RETURN_IF_HIPDNN_FRONTEND_ERROR(
            hlo_to_hipdnn[hlo] = graph.conv_wgrad(
                operand(1), operand(0),
                set_conv_attr(graph::Conv_wgrad_attributes())));
      } else {
        return absl::UnimplementedError(
            absl::StrCat("Unimplemented conv type: ",
                         static_cast<int>(conv_adapter->convolution_kind_),
                         " in instruction: ", hlo->ToString()));
      }
      // hipDNN requires output dims to be set for conv dgrad and wgrad, it is
      // not required for fprop but we do it anyway for simplicity
      const std::optional<CudnnTensorLayout> dims =
          conv_adapter->DimensionsAndStrides(*hlo);
      RETURN_IF_HIPDNN_FRONTEND_ERROR(hlo_to_hipdnn[hlo]->set_dim(dims->sizes));
    } else {
      return absl::UnimplementedError(
          absl::StrCat("Unimplemented operation: ", hlo->ToString()));
    }
    if (hlo_to_hipdnn[hlo] == nullptr) {
      return absl::InternalError(absl::StrCat(
          "Creation of the operation failed for: ", hlo->ToString()));
    }
    std::optional<fe::DataType_t> data_type =
        ToHipDnnDataType(hlo->shape().element_type());
    if (!data_type.has_value()) {
      return absl::UnimplementedError(
          absl::StrCat("Unimplemented data type: ",
                       PrimitiveType_Name(hlo->shape().element_type()),
                       " in instruction: ", hlo->ToString()));
    }
    // hipDNN: the result of a convolution that an activation is applied to has
    // the type FLOAT, whatever the type of the convolution is. The MIOpen
    // engines of hipDNN decline the graph of the two otherwise. It is a tensor
    // of the graph only: the result of the fusion is that of the activation
    // and has the type of the instruction. With a bias in between, the result
    // of the convolution keeps its type.
    if (epilogue.has_value() && epilogue->bias_add == nullptr &&
        hlo == &conv_adapter->conv_) {
      data_type = fe::DataType_t::FLOAT;
    }
    RETURN_IF_HIPDNN_FRONTEND_ERROR(hlo_to_hipdnn[hlo]
                                        ->set_data_type(data_type.value())
                                        .set_name(std::string(hlo->name())));
  }

  std::vector<HloInstruction*> outputs;
  if (instructions.back()->shape().IsTuple()) {
    for (auto operand : instructions.back()->operands()) {
      if (!operand->IsCustomCall(kWorkspaceAllocationCustomCallTarget)) {
        outputs.push_back(operand);
      }
    }
  } else {
    outputs.push_back(instructions.back());
  }

  for (int i = 0; i < outputs.size(); ++i) {
    HloInstruction* output = outputs[i];
    std::optional<CudnnTensorLayout> dims =
        conv_adapter->DimensionsAndStrides(*output);
    if (!dims.has_value()) {
      return absl::UnimplementedError(absl::StrCat(
          "Unsupported dimensions for output: ", output->ToString()));
    }
    RETURN_IF_HIPDNN_FRONTEND_ERROR(
        hlo_to_hipdnn[output]
            ->set_output(true)
            .set_dim(dims->sizes)
            .set_stride(dims->strides)
            .set_uid(se::gpu::CuDnnTensorUID(fusion.operand_count() + i)));
  }

  if (!fusion.GetModule()->config().debug_options().xla_dump_to().empty()) {
    // hipDNN: the graph is dumped as the JSON text that the frontend writes
    // without a JSON library, which XLA builds it without. Writing it lowers
    // the graph to hipDNN's backend, which can fail for a graph that hipDNN
    // does not accept. The dump then has the error: it is what Prepare() will
    // report.
    std::pair<std::string, fe::error_t> dump;
    absl::Status dump_status = HIPDNN_FRONTEND_STATUS(dump = graph.to_json());
    if (dump_status.ok()) {
      dump_status = HIPDNN_FRONTEND_STATUS(dump.second);
    }
    DumpToFileInDirOrStdout(
        /*module=*/*fusion.GetModule(),
        /*file_prefix=*/"",
        /*file_suffix=*/
        absl::StrCat("hipdnn_fusion_", fusion.name(), ".json"),
        /*contents=*/dump_status.ok() ? dump.first : dump_status.ToString());
  }

  return se::gpu::HipDnnGraph(std::move(graph));
}

se::EngineOptions GetEngineOptions(const HloFusionInstruction& hlo) {
  PrecisionConfig precision_config = GetPrecisionConfig(hlo);

  bool allow_tf32 =
      tsl::tensor_float_32_execution_enabled() &&
      absl::c_all_of(precision_config.operand_precision(), [](int precision) {
        return precision <= PrecisionConfig::HIGH;
      });
  // hipDNN: there is no engine to restrict a fusion without a GEMM to, as the
  // cuDNN file does. hipDNN has no such engine and this file compiles no such
  // fusion.
  return se::EngineOptions{RequireDeterminism(hlo.GetModule()->config()),
                           allow_tf32,
                           /*require_command_buffer=*/false,
                           /*force_tensor_ir=*/false};
}

// hipDNN: returns the DNN support of the device of `stream_exec`, with which
// hipDNN graphs are compiled, after checking that hipDNN can be used on that
// device. It stands in for ResolveCudnnSupport(): hipDNN has no deviceless
// compilation, so a device is required, and hipDNN is loaded at the first call
// that needs it and can turn out not to be usable.
absl::StatusOr<se::dnn::DnnSupport*> ResolveHipDnnSupport(
    se::StreamExecutor* absl_nullable stream_exec) {
  if (stream_exec == nullptr) {
    return absl::UnimplementedError(
        "hipDNN cannot be used without a device: it selects the engines for, "
        "and builds the execution plans of, a graph on the device that runs "
        "it. Compiling for a device that is not attached (deviceless or "
        "ahead-of-time compilation) is not supported with hipDNN.");
  }
  if (stream_exec->GetPlatform()->id() != se::rocm::kROCmPlatformId) {
    return absl::FailedPreconditionError(absl::StrCat(
        "hipDNN needs a ROCm device, and the device is one of the platform ",
        stream_exec->GetPlatform()->Name(), "."));
  }
  se::dnn::DnnSupport* dnn_support = stream_exec->AsDnn();
  if (dnn_support == nullptr) {
    return absl::FailedPreconditionError(
        "hipDNN cannot be used on the device: the device has no DNN support, "
        "which on ROCm means that MIOpen could not be initialized.");
  }
  ABSL_RETURN_IF_ERROR(se::gpu::CheckHipDnnAvailable(dnn_support));
  return dnn_support;
}

absl::StatusOr<se::gpu::HipDnnGraph> PrepareGraph(
    se::dnn::DnnSupport* dnn_support,
    const se::DeviceDescription& gpu_device_info,
    const HloFusionInstruction& hlo) {
  // hipDNN: hipDNN has to be loaded before the first call into its frontend,
  // which building a graph makes. Without a device this is the error.
  ABSL_RETURN_IF_ERROR(se::gpu::CheckHipDnnAvailable(dnn_support));
  ABSL_ASSIGN_OR_RETURN(se::gpu::HipDnnGraph graph,
                        HloFusionToHipDnnGraph(hlo));
  absl::Status status =
      graph.Prepare(dnn_support, gpu_device_info, GetEngineOptions(hlo));
  if (!status.ok()) {
    // hipDNN: hipDNN has one message for every graph that its engines do not
    // run, and none of them says which graph it is. Name the fusion and its
    // convolution.
    const HloInstruction* conv = hlo_query::GetFirstInstructionWithOpcode(
        *hlo.fused_instructions_computation(), HloOpcode::kConvolution);
    tsl::errors::AppendToMessage(
        &status, "\nhipDNN has no execution plan for the fusion ", hlo.name(),
        " of the convolution: ", conv->ToString());
    return status;
  }
  return graph;
}

absl::StatusOr<HloInstruction*> AddWorkspace(HloInstruction& fusion,
                                             const int64_t workspace_size) {
  HloComputation* computation = fusion.fused_instructions_computation();
  HloInstruction* custom_call =
      computation->AddInstruction(HloInstruction::CreateCustomCall(
          ShapeUtil::MakeShape(S8, {workspace_size}), {},
          kWorkspaceAllocationCustomCallTarget));
  HloInstruction* output_tuple;
  bool is_tuple_output =
      computation->root_instruction()->opcode() == HloOpcode::kTuple;
  if (is_tuple_output) {
    std::vector<HloInstruction*> operands;
    operands.insert(operands.begin(),
                    computation->root_instruction()->operands().begin(),
                    computation->root_instruction()->operands().end());
    operands.push_back(custom_call);
    output_tuple =
        computation->AddInstruction(HloInstruction::CreateTuple(operands));
    ABSL_RETURN_IF_ERROR(computation->ReplaceInstructionWithDifferentShape(
        computation->root_instruction(), output_tuple));
  } else {
    output_tuple = computation->AddInstruction(HloInstruction::CreateTuple(
        {computation->root_instruction(), custom_call}));
  }
  computation->set_root_instruction(output_tuple, true);
  HloInstruction* new_fusion = fusion.parent()->AddInstruction(
      fusion.CloneWithNewShape(output_tuple->shape()));
  ABSL_RETURN_IF_ERROR(new_fusion->CopyAllControlDepsFrom(&fusion));
  ABSL_RETURN_IF_ERROR(fusion.DropAllControlDeps());
  if (is_tuple_output) {
    ABSL_RETURN_IF_ERROR(fusion.parent()->ReplaceInstructionWithDifferentShape(
        &fusion, new_fusion));
  } else {
    ABSL_RETURN_IF_ERROR(
        fusion.ReplaceAllUsesWith(fusion.parent()->AddInstruction(
            HloInstruction::CreateGetTupleElement(new_fusion, 0))));
    ABSL_RETURN_IF_ERROR(fusion.parent()->RemoveInstruction(&fusion));
  }
  return new_fusion;
}

class HipDnnFusionVisitor : public DfsHloRewriteVisitor {
 public:
  explicit HipDnnFusionVisitor(se::StreamExecutor* stream_exec,
                               const se::DeviceDescription& gpu_device_info,
                               BinaryMap& compilation_results,
                               CompiledCudnnGraphCache* absl_nullable cache)
      : stream_exec_(stream_exec),
        gpu_device_info_(gpu_device_info),
        compilation_results_(compilation_results),
        cache_(cache),
        device_fingerprint_(gpu_device_info) {}

  absl::Status HandleFusion(HloInstruction* hlo) override {
    ABSL_ASSIGN_OR_RETURN(auto gpu_config,
                          hlo->backend_config<GpuBackendConfig>());
    const FusionBackendConfig& fusion_backend_config =
        gpu_config.fusion_backend_config();
    if (fusion_backend_config.kind() != kCuDnnFusionKind) {
      // hipDNN: a fusion of another kind is compiled by an emitter of XLA.
      // One with a convolution that has a kind is a hipDNN fusion that hipDNN
      // has no plan for: where the autotuner does not choose, a fusion that no
      // backend compiles gets the config of the default emitter, which would
      // compile the convolution as a loop nest. The convolution would then be
      // run neither by hipDNN nor by MIOpen, and nothing would say so.
      return CheckHasNoConvolutionForHipDnn(hlo);
    }
    VLOG(4) << "Processing " << hlo->ToString();

    absl::Status status = ProcessHipDnnFusion(hlo, gpu_config);
    if (!status.ok()) {
      tsl::errors::AppendToMessage(
          &status, "\nFailed to process hipDNN fusion: ", hlo->ToString(),
          "\nComputation:\n",
          hlo->fused_instructions_computation()->ToString());
    }
    return status;
  }

 private:
  // hipDNN: returns an error if the fusion `hlo`, which is not a hipDNN
  // fusion, has a convolution that hipDNN was to run. The error has the reason
  // that hipDNN gives for not running the fusion.
  absl::Status CheckHasNoConvolutionForHipDnn(const HloInstruction* hlo) {
    const HloInstruction* conv = nullptr;
    for (const HloInstruction* instruction :
         hlo->fused_instructions_computation()->instructions()) {
      if (HloPredicateIsOp<HloOpcode::kConvolution>(instruction) &&
          Cast<HloConvolutionInstruction>(instruction)->convolution_kind() !=
              CONVOLUTION_KIND_UNSET) {
        conv = instruction;
        break;
      }
    }
    if (conv == nullptr) {
      return absl::OkStatus();
    }
    // Compile the fusion as the hipDNN fusion that it was, for the error.
    const absl::Status reason = [&]() -> absl::Status {
      ABSL_ASSIGN_OR_RETURN(se::dnn::DnnSupport * dnn_support,
                            ResolveHipDnnSupport(stream_exec_));
      ABSL_ASSIGN_OR_RETURN(se::gpu::HipDnnGraph graph,
                            PrepareGraph(dnn_support, gpu_device_info_,
                                         *Cast<HloFusionInstruction>(hlo)));
      int64_t plan_count = 0;
      RETURN_IF_HIPDNN_FRONTEND_ERROR(
          plan_count = graph.Graph().get_execution_plan_count());
      absl::Status build_status =
          absl::InternalError("hipDNN has no execution plan for the fusion.");
      for (int64_t plan_id = 0; plan_id < plan_count; ++plan_id) {
        build_status = graph.Build(dnn_support, gpu_device_info_, plan_id);
        if (build_status.ok()) {
          break;
        }
      }
      return build_status;
    }();
    return absl::FailedPreconditionError(absl::StrCat(
        "--xla_gpu_enable_hipdnn is set, but hipDNN does not run the "
        "convolution ",
        conv->ToString(), " of the fusion ", hlo->name(),
        ", and XLA would compile the convolution as a loop nest instead.\n",
        reason.ok()
            ? "hipDNN has an execution plan for the fusion, which was not "
              "chosen for it."
            : reason.message(),
        "\nWithout the flag, convolutions are compiled for MIOpen."));
  }

  absl::Status ProcessHipDnnFusion(HloInstruction*& hlo,
                                   GpuBackendConfig& gpu_config) {
    const FusionBackendConfig& fusion_backend_config =
        gpu_config.fusion_backend_config();

    auto compile_graph = [&]() -> absl::StatusOr<se::gpu::HipDnnGraph> {
      HloFusionInstruction* fusion = DynCast<HloFusionInstruction>(hlo);
      ABSL_ASSIGN_OR_RETURN(se::dnn::DnnSupport * dnn_support,
                            ResolveHipDnnSupport(stream_exec_),
                            _ << "failed to resolve hipDNN support for fusion: "
                              << fusion->ToString());
      ABSL_ASSIGN_OR_RETURN(
          se::gpu::HipDnnGraph graph,
          PrepareGraph(dnn_support, gpu_device_info_, *fusion));
      // hipDNN: with determinism required, the plans that are not
      // deterministic stay in the list of the plans of the graph, and cannot
      // be built.
      int64_t plan_count = 0;
      RETURN_IF_HIPDNN_FRONTEND_ERROR(
          plan_count = graph.Graph().get_execution_plan_count());

      if (fusion_backend_config.has_cudnn_fusion_config() &&
          fusion_backend_config.cudnn_fusion_config().has_plan_id()) {
        const int64_t plan_id =
            fusion_backend_config.cudnn_fusion_config().plan_id();
        VLOG(4) << "Plan ID: " << plan_id;
        // Build single plan with given ID.
        if (plan_id >= plan_count) {
          return absl::InternalError("hipDNN graph plan does not exist.");
        }
        ABSL_RETURN_IF_ERROR(
            graph.Build(dnn_support, gpu_device_info_, plan_id));
      } else {
        // Build plans one by one till first successful when no plan_id was
        // provided.
        int64_t plan_id = 0;
        // hipDNN: the error of the last plan that could not be built is kept
        // for the message. With determinism required, it is what says that the
        // plans of the graph are not deterministic.
        absl::Status build_status;
        for (; plan_id < plan_count; ++plan_id) {
          VLOG(7) << "Trying plan ID " << plan_id;
          build_status = graph.Build(dnn_support, gpu_device_info_, plan_id);
          if (build_status.ok()) {
            VLOG(7) << "Successfully built plan ID " << plan_id;
            break;
          }
        }
        if (plan_id == plan_count) {
          return absl::InternalError(absl::StrCat(
              "No hipDNN plans can be built. ", build_status.message()));
        }
        CuDnnFusionConfig* cudnn_config =
            gpu_config.mutable_fusion_backend_config()
                ->mutable_cudnn_fusion_config();
        cudnn_config->set_plan_id(plan_id);
        ABSL_RETURN_IF_ERROR(hlo->set_backend_config(gpu_config));
      }
      return graph;
    };

    // hipDNN: the graph is serialized by HipDnnGraph. hipDNN does not
    // serialize the plans of its MIOpen engines, so that the plan has to be
    // built again when the graph is deserialized, and HipDnnGraph adds what
    // that takes.
    auto serialize_graph =
        [](const se::gpu::HipDnnGraph& graph) -> absl::StatusOr<std::string> {
      return graph.Serialize();
    };

    auto get_compiled_graph = [&](absl::string_view fingerprint)
        -> absl::StatusOr<CompiledCudnnGraph> {
      HloFusionInstruction* fusion = DynCast<HloFusionInstruction>(hlo);
      // hipDNN: a graph is always built with a handle. There is no deviceless
      // compilation.
      const bool deviceless = false;
      const se::EngineOptions options = GetEngineOptions(*fusion);
      const CuDnnFusionConfig& cudnn_config =
          fusion_backend_config.cudnn_fusion_config();
      CompiledCudnnGraphCacheKey key{
          device_fingerprint_,
          deviceless,
          options.require_determinism,
          options.allow_tf32,
          options.force_tensor_ir,
          cudnn_config.has_plan_id() ? std::optional(cudnn_config.plan_id())
                                     : std::nullopt,
          ComputationFingerprint{std::string(fingerprint)}};
      std::optional<CompiledCudnnGraph> cached;
      if (cache_ != nullptr) {
        cached = cache_->Lookup(key);
      }
      if (cached.has_value()) {
        if (!cudnn_config.has_plan_id()) {
          gpu_config.mutable_fusion_backend_config()
              ->mutable_cudnn_fusion_config()
              ->set_plan_id(cached->plan_id);
          ABSL_RETURN_IF_ERROR(hlo->set_backend_config(gpu_config));
        }
        if (!hlo->GetModule()->config().debug_options().xla_dump_to().empty()) {
          // Converting the fusion dumps its hipDNN graph.
          ABSL_RETURN_IF_ERROR(ResolveHipDnnSupport(stream_exec_).status());
          ABSL_RETURN_IF_ERROR(HloFusionToHipDnnGraph(*fusion).status());
        }
        return *std::move(cached);
      }
      ABSL_ASSIGN_OR_RETURN(const se::gpu::HipDnnGraph graph, compile_graph());
      ABSL_ASSIGN_OR_RETURN(std::string serialized, serialize_graph(graph));
      // hipDNN: the size of the workspace is the one that HipDnnGraph recorded
      // when it built the plan, which is also the one that it serialized. The
      // plan that is built when the graph is deserialized is held to it.
      ABSL_ASSIGN_OR_RETURN(const int64_t workspace_size,
                            graph.WorkspaceSize());
      CompiledCudnnGraph compiled{
          fusion_backend_config.cudnn_fusion_config().plan_id(), workspace_size,
          std::move(serialized)};
      if (cache_ != nullptr) {
        cache_->Insert(std::move(key), compiled);
      }
      return compiled;
    };

    if (IsWorkspaceAllocationRoot(*hlo->fused_expression_root())) {
      // The graph already has a workspace.
      const std::string fingerprint = emitters::GetComputationFingerprint(
          hlo->fused_instructions_computation(), {});
      if (auto it = compilation_results_.find(fingerprint);
          it == compilation_results_.cend()) {
        ABSL_ASSIGN_OR_RETURN(const se::gpu::HipDnnGraph graph,
                              compile_graph());
        // hipDNN: the workspace that a plan of a convolution needs depends on
        // the state of MIOpen's find database when the plan is built, so the
        // plan that was built now can need another workspace than the plan
        // that the workspace of the fusion was allocated for. A smaller one is
        // fine. A larger one is not: the MIOpen engines take the workspace
        // that they are given to be large enough.
        const HloInstruction* root = hlo->fused_expression_root();
        const int64_t allocated_workspace_size = ShapeUtil::ByteSizeOf(
            root->operand(root->operand_count() - 1)->shape());
        ABSL_ASSIGN_OR_RETURN(const int64_t workspace_size,
                              graph.WorkspaceSize());
        if (workspace_size > allocated_workspace_size) {
          return absl::FailedPreconditionError(absl::StrCat(
              "The hipDNN execution plan of the fusion needs a workspace of ",
              workspace_size, " bytes, and the fusion has one of ",
              allocated_workspace_size,
              " bytes. The workspace of a plan depends on the state of "
              "MIOpen's find database, which differs from the state it had "
              "when the workspace was added to the fusion: the module has to "
              "be optimized again."));
        }
        ABSL_ASSIGN_OR_RETURN(const std::string serialized,
                              serialize_graph(graph));
        compilation_results_.insert(it, {fingerprint, serialized});
      }
      return absl::OkStatus();
    }

    auto add_workspace = [&](const int64_t workspace_size) {
      if (workspace_size > 0) {
        ABSL_ASSIGN_OR_RETURN(hlo, AddWorkspace(*hlo, workspace_size));
        SetVisited(*hlo);
      }
      return absl::OkStatus();
    };

    const std::string fingerprint_without_workspace =
        emitters::GetComputationFingerprint(
            hlo->fused_instructions_computation(), {});

    auto workspace_size_it =
        workspace_sizes_.find(fingerprint_without_workspace);
    if (workspace_size_it == workspace_sizes_.cend()) {
      ABSL_ASSIGN_OR_RETURN(CompiledCudnnGraph compiled,
                            get_compiled_graph(fingerprint_without_workspace));
      workspace_sizes_.insert(workspace_size_it, {fingerprint_without_workspace,
                                                  compiled.workspace_size});
      ABSL_RETURN_IF_ERROR(add_workspace(compiled.workspace_size));
      compilation_results_[emitters::GetComputationFingerprint(
          hlo->fused_instructions_computation(), {})] =
          std::move(compiled.serialized_graph);
    } else {
      VLOG(4) << "Cache hit.";
      ABSL_RETURN_IF_ERROR(add_workspace(workspace_size_it->second));
    }

    MarkAsChanged();
    return absl::OkStatus();
  }

 private:
  se::StreamExecutor* stream_exec_;
  const se::DeviceDescription& gpu_device_info_;
  // <HLO computation fingerprint, serialized compiled hipDNN graph>.
  BinaryMap& compilation_results_;
  CompiledCudnnGraphCache* absl_nullable cache_;
  DeviceFingerprint device_fingerprint_;
  absl::flat_hash_map<std::string, int64_t> workspace_sizes_;
};

}  // namespace

absl::StatusOr<bool> HipDnnFusionCompiler::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  XLA_SCOPED_LOGGING_TIMER("hipDNN fusion compiler");
  return HipDnnFusionVisitor(stream_exec_, gpu_device_info_,
                             compilation_results_, cache_)
      .RunOnModule(module, execution_threads);
}

absl::StatusOr<int> HipDnnFusionCompiler::GetAvailablePlanCount(
    se::dnn::DnnSupport* dnn_support,
    const se::DeviceDescription& gpu_device_info,
    const HloFusionInstruction& hlo) {
  ABSL_ASSIGN_OR_RETURN(auto graph,
                        PrepareGraph(dnn_support, gpu_device_info, hlo));
  int64_t plan_count = 0;
  RETURN_IF_HIPDNN_FRONTEND_ERROR(plan_count =
                                      graph.Graph().get_execution_plan_count());
  // hipDNN: with determinism required, the plans that are not deterministic
  // stay in the list of the plans of the graph and cannot be built, and they
  // come first: the first `xla_gpu_cudnn_gemm_max_plans` plans can be plans
  // of which none can be built. The limit is there to bound what the autotuner
  // compares, and with determinism required it compares nothing: the first
  // plan that can be built is taken. So the limit does not apply then.
  if (GetEngineOptions(hlo).require_determinism) {
    return static_cast<int32_t>(plan_count);
  }
  return std::min(
      static_cast<int32_t>(plan_count),
      hlo.GetModule()->config().debug_options().xla_gpu_cudnn_gemm_max_plans());
}

absl::Status HipDnnFusionCompiler::CheckAvailable(
    se::StreamExecutor* absl_nullable stream_exec) {
  return ResolveHipDnnSupport(stream_exec).status();
}

absl::StatusOr<std::string> HipDnnFusionCompiler::GetLoadedVersion() {
  return se::gpu::GetLoadedHipDnnVersion();
}

}  // namespace gpu
}  // namespace xla
