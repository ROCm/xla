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

#include "xla/backends/gpu/hlo/transforms/hipdnn_fusion_utils.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/hlo/transforms/conv_dimension_adapter.h"
#include "xla/backends/gpu/hlo/transforms/cudnn_fusion_utils.h"
#include "xla/backends/gpu/hlo/utils/conv_utils.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/service/gpu/cudnn_support_utils.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/rocm/hipdnn_graph_spec.pb.h"
#include "xla/tsl/protobuf/dnn.pb.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::stream_executor::gpu::HipDnnConvSpec;
using ::stream_executor::gpu::HipDnnGraphSpec;
using ::stream_executor::gpu::HipDnnNodeSpec;
using ::stream_executor::gpu::HipDnnPointwiseSpec;
using ::stream_executor::gpu::HipDnnTensorSpec;

// Returns the value of `hlo` if it is a finite scalar constant or a broadcast
// of one.
std::optional<float> ScalarConstantValue(const HloInstruction* hlo) {
  if (hlo->opcode() == HloOpcode::kBroadcast) {
    hlo = hlo->operand(0);
  }
  if (hlo->opcode() != HloOpcode::kConstant ||
      !ShapeUtil::IsScalar(hlo->shape())) {
    return std::nullopt;
  }
  const std::optional<double> value = hlo->literal().GetAsDouble({});
  if (!value.has_value() || !std::isfinite(*value)) {
    return std::nullopt;
  }
  return static_cast<float>(*value);
}

// Whether `broadcast` spreads one value per output feature over the result of
// a convolution with `feature_count` output features along `feature_dim`.
bool IsBiasBroadcast(const HloInstruction* broadcast, int64_t feature_dim,
                     int64_t feature_count) {
  const Shape& bias_shape = broadcast->operand(0)->shape();
  if (ShapeUtil::ElementsIn(bias_shape) != feature_count) {
    return false;
  }
  for (int64_t i = 0; i < bias_shape.dimensions().size(); ++i) {
    if (bias_shape.dimensions(i) != 1 &&
        broadcast->dimensions(i) != feature_dim) {
      return false;
    }
  }
  return true;
}

// The only user of `hlo` if the value of `hlo` is not needed anywhere else.
HloInstruction* OnlyConsumer(const HloInstruction* hlo) {
  if (hlo->user_count() != 1 || hlo->IsRoot()) {
    return nullptr;
  }
  return hlo->users().front();
}

// Returns the operand of the binary instruction `hlo` that is not `operand`,
// or nullptr if both are.
const HloInstruction* OtherOperand(const HloInstruction* hlo,
                                   const HloInstruction* operand) {
  if (hlo->operand(0) == operand) {
    return hlo->operand(1) == operand ? nullptr : hlo->operand(1);
  }
  return hlo->operand(0);
}

absl::StatusOr<se::dnn::DataType> ToDnnDataType(PrimitiveType type) {
  switch (type) {
    case F16:
      return se::dnn::DataType::kHalf;
    case BF16:
      return se::dnn::DataType::kBF16;
    case F32:
      return se::dnn::DataType::kFloat;
    default:
      return Unimplemented("hipDNN convolutions take f16, bf16 or f32, not %s",
                           PrimitiveType_Name(type));
  }
}

// Appends a tensor to `spec` and returns its index.
int AddTensor(HipDnnGraphSpec& spec, absl::string_view name,
              HipDnnTensorSpec::Kind kind, se::dnn::DataType type,
              const CudnnTensorLayout& layout, int operand_index = 0) {
  HipDnnTensorSpec* tensor = spec.add_tensors();
  tensor->set_kind(kind);
  tensor->set_name(name);
  tensor->set_data_type(type);
  tensor->mutable_dims()->Add(layout.sizes.begin(), layout.sizes.end());
  tensor->mutable_strides()->Add(layout.strides.begin(), layout.strides.end());
  if (kind == HipDnnTensorSpec::OPERAND) {
    tensor->set_operand_index(operand_index);
  }
  return spec.tensors_size() - 1;
}

}  // namespace

std::optional<HipDnnConvEpilogue> MatchHipDnnConvEpilogue(
    const HloInstruction* conv) {
  const HloConvolutionInstruction* convolution =
      DynCast<HloConvolutionInstruction>(conv);
  if (convolution == nullptr ||
      convolution->convolution_kind() != CONVOLUTION_KIND_FPROP) {
    return std::nullopt;
  }
  const int64_t feature_dim =
      conv->convolution_dimension_numbers().output_feature_dimension();
  const int64_t feature_count = conv->shape().dimensions(feature_dim);

  HipDnnConvEpilogue epilogue;
  const HloInstruction* current = conv;
  HloInstruction* user = OnlyConsumer(current);

  // The bias.
  if (user != nullptr && user->opcode() == HloOpcode::kAdd &&
      user->shape() == conv->shape()) {
    const HloInstruction* other = OtherOperand(user, current);
    if (other != nullptr && other->opcode() == HloOpcode::kBroadcast &&
        IsBiasBroadcast(other, feature_dim, feature_count)) {
      epilogue.bias_add = user;
      epilogue.bias_broadcast =
          user->mutable_operand(user->operand(0) == current ? 1 : 0);
      epilogue.instructions.push_back(user);
      current = user;
      user = OnlyConsumer(current);
    }
  }

  // The rectifier. hipDNN has no engine that fuses only a bias.
  if (user == nullptr || user->shape() != conv->shape()) {
    return std::nullopt;
  }
  if (user->opcode() == HloOpcode::kMaximum) {
    const HloInstruction* bound = OtherOperand(user, current);
    const std::optional<float> lower_clip =
        bound == nullptr ? std::nullopt : ScalarConstantValue(bound);
    if (!lower_clip.has_value()) {
      return std::nullopt;
    }
    epilogue.lower_clip = *lower_clip;
    epilogue.instructions.push_back(user);

    // An optional upper clip.
    HloInstruction* minimum = OnlyConsumer(user);
    if (minimum != nullptr && minimum->opcode() == HloOpcode::kMinimum &&
        minimum->shape() == conv->shape()) {
      const HloInstruction* upper_bound = OtherOperand(minimum, user);
      const std::optional<float> upper_clip =
          upper_bound == nullptr ? std::nullopt
                                 : ScalarConstantValue(upper_bound);
      if (upper_clip.has_value() && *upper_clip > *lower_clip) {
        epilogue.upper_clip = upper_clip;
        epilogue.instructions.push_back(minimum);
      }
    }
    return epilogue;
  }
  if (user->opcode() == HloOpcode::kClamp && user->operand(1) == current &&
      user->operand(0) != current && user->operand(2) != current) {
    const std::optional<float> lower_clip =
        ScalarConstantValue(user->operand(0));
    const std::optional<float> upper_clip =
        ScalarConstantValue(user->operand(2));
    if (!lower_clip.has_value() || !upper_clip.has_value() ||
        !(*upper_clip > *lower_clip)) {
      return std::nullopt;
    }
    epilogue.lower_clip = *lower_clip;
    epilogue.upper_clip = upper_clip;
    epilogue.instructions.push_back(user);
    return epilogue;
  }
  return std::nullopt;
}

absl::StatusOr<HipDnnGraphSpec> HipDnnConvFusionSpec(
    const HloFusionInstruction& fusion, bool with_epilogue) {
  const HloComputation& computation = *fusion.fused_instructions_computation();
  const HloInstruction* conv = hlo_query::GetFirstInstructionWithOpcode(
      computation, HloOpcode::kConvolution);
  if (conv == nullptr) {
    return InvalidArgument("Fusion %s has no convolution.", fusion.name());
  }
  ABSL_ASSIGN_OR_RETURN(std::optional<ConvDimensionAdapter> adapter,
                        ConvDimensionAdapter::Create(*conv));
  if (!adapter.has_value()) {
    return InvalidArgument("The convolution of fusion %s has no kind.",
                           fusion.name());
  }
  const HloInstruction* lhs = conv->operand(0);
  const HloInstruction* rhs = conv->operand(1);
  if (lhs->opcode() != HloOpcode::kParameter ||
      rhs->opcode() != HloOpcode::kParameter) {
    return Unimplemented(
        "hipDNN has no graph for a convolution whose operands are computed "
        "in its fusion: %s",
        fusion.name());
  }

  // The graph produces the root, or the first element of the root once the
  // fusion has been given a workspace.
  const HloInstruction* result = computation.root_instruction();
  if (result->opcode() == HloOpcode::kTuple) {
    if (result->operand_count() != 2 ||
        !result->operand(1)->IsCustomCall(
            kWorkspaceAllocationCustomCallTarget)) {
      return Unimplemented(
          "hipDNN has no graph for a convolution fusion with several "
          "results: %s",
          fusion.name());
    }
    result = result->operand(0);
  }
  std::optional<HipDnnConvEpilogue> epilogue = MatchHipDnnConvEpilogue(conv);
  if (result != (epilogue.has_value() ? epilogue->result() : conv)) {
    return Unimplemented(
        "hipDNN has no graph for what fusion %s computes after its "
        "convolution.",
        fusion.name());
  }
  const HloInstruction* bias = nullptr;
  if (epilogue.has_value() && epilogue->bias_broadcast != nullptr) {
    bias = epilogue->bias_broadcast->operand(0);
    if (bias->opcode() != HloOpcode::kParameter) {
      return Unimplemented(
          "hipDNN has no graph for a bias that is computed in its fusion: %s",
          fusion.name());
    }
  }
  const int64_t input_count = bias == nullptr ? 2 : 3;
  if (fusion.operand_count() != input_count) {
    return Unimplemented(
        "The hipDNN graph of fusion %s takes %d operands, but the fusion has "
        "%d.",
        fusion.name(), input_count, fusion.operand_count());
  }
  if (!with_epilogue) {
    epilogue.reset();
    bias = nullptr;
  }

  const PrimitiveType element_type = conv->shape().element_type();
  if (lhs->shape().element_type() != element_type ||
      rhs->shape().element_type() != element_type) {
    return Unimplemented(
        "hipDNN convolutions take operands and results of one type: %s",
        fusion.name());
  }
  ABSL_ASSIGN_OR_RETURN(const se::dnn::DataType io_type,
                        ToDnnDataType(element_type));

  // The adapter, which cuDNN shares, describes a convolution with a single
  // spatial dimension as [N, C, 1, W]: cuDNN has no graphs of lower rank.
  // hipDNN has, as [N, C, W], and that is how such a convolution is described
  // to it. Its engines then see the convolution they are tuned for (they pick
  // slower kernels for the same convolution with a dummy dimension in front
  // of the spatial one), and the gradients, whose engines take the layout of
  // a tensor from all of its strides, have a layout they recognize.
  const bool drop_dummy_dimension =
      conv->convolution_dimension_numbers().input_spatial_dimensions_size() ==
      1;
  auto layout_of =
      [&](const HloInstruction& hlo) -> absl::StatusOr<CudnnTensorLayout> {
    std::optional<CudnnTensorLayout> layout =
        adapter->DimensionsAndStrides(hlo);
    if (!layout.has_value()) {
      return Internal("Cannot describe the layout of %s to hipDNN.",
                      hlo.name());
    }
    if (drop_dummy_dimension) {
      if (layout->sizes.size() != 4 || layout->sizes[2] != 1) {
        return Internal("Unexpected layout of %s.", hlo.name());
      }
      layout->sizes.erase(layout->sizes.begin() + 2);
      layout->strides.erase(layout->strides.begin() + 2);
    }
    return *layout;
  };
  ABSL_ASSIGN_OR_RETURN(const CudnnTensorLayout lhs_layout, layout_of(*lhs));
  ABSL_ASSIGN_OR_RETURN(const CudnnTensorLayout rhs_layout, layout_of(*rhs));
  ABSL_ASSIGN_OR_RETURN(const CudnnTensorLayout result_layout,
                        layout_of(*conv));

  HipDnnGraphSpec spec;
  spec.set_io_data_type(io_type);
  HipDnnConvSpec::Kind kind;
  absl::string_view lhs_name, rhs_name, result_name;
  switch (adapter->convolution_kind_) {
    case CONVOLUTION_KIND_FPROP:
      kind = HipDnnConvSpec::FPROP;
      spec.set_name("conv_fprop");
      lhs_name = "x";
      rhs_name = "w";
      result_name = "y";
      break;
    case CONVOLUTION_KIND_DGRAD:
      kind = HipDnnConvSpec::DGRAD;
      spec.set_name("conv_dgrad");
      lhs_name = "dy";
      rhs_name = "w";
      result_name = "dx";
      break;
    case CONVOLUTION_KIND_WGRAD:
      kind = HipDnnConvSpec::WGRAD;
      spec.set_name("conv_wgrad");
      lhs_name = "x";
      rhs_name = "dy";
      result_name = "dw";
      break;
    default:
      return InvalidArgument("The convolution of fusion %s has no kind.",
                             fusion.name());
  }

  // The results of the fusion follow its operands. The fusion of the
  // convolution alone has the operands of the convolution, in their order.
  const int lhs_operand_index = with_epilogue ? lhs->parameter_number() : 0;
  const int rhs_operand_index = with_epilogue ? rhs->parameter_number() : 1;
  const int result_operand_index = with_epilogue ? fusion.operand_count() : 2;
  const int lhs_tensor = AddTensor(spec, lhs_name, HipDnnTensorSpec::OPERAND,
                                   io_type, lhs_layout, lhs_operand_index);
  const int rhs_tensor = AddTensor(spec, rhs_name, HipDnnTensorSpec::OPERAND,
                                   io_type, rhs_layout, rhs_operand_index);
  // Values inside the graph are f32, whatever the type of its operands.
  const int conv_tensor =
      epilogue.has_value()
          ? AddTensor(spec, "conv", HipDnnTensorSpec::VIRTUAL,
                      se::dnn::DataType::kFloat, result_layout)
          : AddTensor(spec, result_name, HipDnnTensorSpec::OPERAND, io_type,
                      result_layout, result_operand_index);

  HipDnnNodeSpec* node = spec.add_nodes();
  node->set_name("conv");
  HipDnnConvSpec* conv_spec = node->mutable_conv();
  conv_spec->set_kind(kind);
  conv_spec->set_lhs(lhs_tensor);
  conv_spec->set_rhs(rhs_tensor);
  conv_spec->set_result(conv_tensor);
  const std::optional<Window> window =
      RestoreWindow(Cast<HloConvolutionInstruction>(conv));
  if (!window.has_value()) {
    return Unimplemented(
        "The convolution of fusion %s has padding hipDNN cannot express.",
        fusion.name());
  }
  for (const WindowDimension& dim : window->dimensions()) {
    if (dim.window_reversal() || dim.base_dilation() != 1 ||
        dim.padding_low() < 0 || dim.padding_high() < 0) {
      return Unimplemented(
          "hipDNN convolutions are cross-correlations without base dilation "
          "and with non-negative padding: %s",
          fusion.name());
    }
    conv_spec->add_pre_padding(dim.padding_low());
    conv_spec->add_post_padding(dim.padding_high());
    conv_spec->add_stride(dim.stride());
    conv_spec->add_dilation(dim.window_dilation());
  }
  if (!epilogue.has_value()) {
    return spec;
  }

  int current_tensor = conv_tensor;
  if (bias != nullptr) {
    // hipDNN takes the bias as [1, K, 1, ...], packed in the layout of the
    // convolution.
    const bool channels_last =
        LayoutUtil::Minor(conv->shape().layout(), 0) ==
        conv->convolution_dimension_numbers().output_feature_dimension();
    const int64_t feature_count = result_layout.sizes[1];
    CudnnTensorLayout bias_layout;
    bias_layout.sizes.assign(result_layout.sizes.size(), 1);
    bias_layout.sizes[1] = feature_count;
    bias_layout.strides.assign(result_layout.sizes.size(),
                               channels_last ? feature_count : 1);
    bias_layout.strides[0] = feature_count;
    bias_layout.strides[1] = 1;
    const int bias_tensor =
        AddTensor(spec, "bias", HipDnnTensorSpec::OPERAND, io_type, bias_layout,
                  bias->parameter_number());
    const int sum_tensor = AddTensor(spec, "sum", HipDnnTensorSpec::VIRTUAL,
                                     se::dnn::DataType::kFloat, result_layout);
    node = spec.add_nodes();
    node->set_name("bias");
    HipDnnPointwiseSpec* add = node->mutable_pointwise();
    add->set_mode(HipDnnPointwiseSpec::ADD);
    add->set_in0(current_tensor);
    add->set_in1(bias_tensor);
    add->set_result(sum_tensor);
    // The one node hipDNN's convolution engines want in the operand type.
    add->set_compute_type(io_type);
    current_tensor = sum_tensor;
    spec.set_name(absl::StrCat(spec.name(), "_bias"));
  }

  const int result_tensor =
      AddTensor(spec, result_name, HipDnnTensorSpec::OPERAND, io_type,
                result_layout, result_operand_index);
  node = spec.add_nodes();
  node->set_name("relu");
  HipDnnPointwiseSpec* relu = node->mutable_pointwise();
  relu->set_mode(HipDnnPointwiseSpec::RELU);
  relu->set_in0(current_tensor);
  relu->set_result(result_tensor);
  relu->set_compute_type(se::dnn::DataType::kFloat);
  if (epilogue->lower_clip != 0) {
    relu->set_relu_lower_clip(epilogue->lower_clip);
  }
  if (epilogue->upper_clip.has_value()) {
    relu->set_relu_upper_clip(*epilogue->upper_clip);
  }
  spec.set_name(absl::StrCat(spec.name(), "_relu"));
  return spec;
}

}  // namespace gpu
}  // namespace xla
