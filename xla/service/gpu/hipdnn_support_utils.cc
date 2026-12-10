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

#include "xla/service/gpu/hipdnn_support_utils.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

#include "absl/algorithm/container.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/literal.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/service/hlo.pb.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/window_util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

bool IsHipDnnEnabled(const DebugOptions& debug_options,
                     const se::GpuComputeCapability& gpu_version) {
  return gpu_version.IsRocm() && debug_options.xla_gpu_enable_hipdnn() &&
         !debug_options.xla_gpu_experimental_disable_binary_libraries();
}

bool IsConvFusionEnabled(const DebugOptions& debug_options,
                         const se::GpuComputeCapability& gpu_version) {
  return debug_options.xla_gpu_experimental_enable_conv_fusion() ||
         IsHipDnnEnabled(debug_options, gpu_version);
}

bool IsConvSupportedByHipDnn(const HloInstruction& conv) {
  if (conv.opcode() != HloOpcode::kConvolution || conv.operand_count() != 2) {
    return false;
  }
  const Shape& input_shape = conv.operand(0)->shape();
  const Shape& kernel_shape = conv.operand(1)->shape();
  const Shape& output_shape = conv.shape();

  // The engines of hipDNN run convolutions of 16-bit and 32-bit floating
  // point numbers, with one type for the inputs and the output.
  const PrimitiveType element_type = output_shape.element_type();
  if (element_type != F16 && element_type != BF16 && element_type != F32) {
    return false;
  }
  if (input_shape.element_type() != element_type ||
      kernel_shape.element_type() != element_type) {
    return false;
  }

  // They run convolutions over one to three spatial dimensions.
  const int spatial_dimensions =
      conv.convolution_dimension_numbers().input_spatial_dimensions_size();
  if (spatial_dimensions < 1 || spatial_dimensions > 3) {
    return false;
  }

  // They compute cross-correlations: a reversed window has no counterpart.
  if (window_util::HasWindowReversal(conv.window())) {
    return false;
  }

  // They do not accept tensors without elements.
  if (ShapeUtil::IsZeroElementArray(input_shape) ||
      ShapeUtil::IsZeroElementArray(kernel_shape) ||
      ShapeUtil::IsZeroElementArray(output_shape)) {
    return false;
  }
  return true;
}

namespace {

// Returns the only user of `hlo` if the value of `hlo` is needed nowhere
// else, and null otherwise.
HloInstruction* OnlyUser(const HloInstruction& hlo) {
  if (hlo.user_count() != 1 || hlo.parent()->root_instruction() == &hlo) {
    return nullptr;
  }
  return hlo.users().front();
}

// Returns the operand of the binary instruction `hlo` that is not `operand`,
// or null if `operand` is not exactly one of the two.
HloInstruction* OtherOperand(HloInstruction* hlo,
                             const HloInstruction* operand) {
  if (hlo->operand_count() != 2 ||
      (hlo->operand(0) == operand) == (hlo->operand(1) == operand)) {
    return nullptr;
  }
  return hlo->mutable_operand(hlo->operand(0) == operand ? 1 : 0);
}

bool IsScalarConstant(const HloInstruction* hlo) {
  return hlo->opcode() == HloOpcode::kConstant &&
         ShapeUtil::IsScalar(hlo->shape());
}

// Returns the constant if `hlo` is a scalar constant or the broadcast of one,
// and null otherwise.
const HloInstruction* AsScalarConstant(const HloInstruction* hlo) {
  if (hlo->opcode() == HloOpcode::kBroadcast) {
    hlo = hlo->operand(0);
  }
  return IsScalarConstant(hlo) ? hlo : nullptr;
}

// Returns whether `hlo` broadcasts an instruction of rank one, with one
// element for each output feature, along the feature dimension of the result
// of `conv`.
bool IsBiasBroadcast(const HloInstruction* hlo, const HloInstruction& conv) {
  if (hlo->opcode() != HloOpcode::kBroadcast) {
    return false;
  }
  const int64_t feature_dimension =
      conv.convolution_dimension_numbers().output_feature_dimension();
  const Shape& bias_shape = hlo->operand(0)->shape();
  return bias_shape.dimensions().size() == 1 &&
         bias_shape.dimensions(0) ==
             conv.shape().dimensions(feature_dimension) &&
         hlo->dimensions().size() == 1 &&
         hlo->dimensions(0) == feature_dimension;
}

// Returns the bounds of the clamp `hlo` if hipDNN can clip at them.
std::optional<HipDnnConvEpilogue::ClampBounds> MatchClampBounds(
    const HloInstruction* hlo) {
  const HloInstruction* lower = AsScalarConstant(hlo->operand(0));
  const HloInstruction* upper = AsScalarConstant(hlo->operand(2));
  if (lower == nullptr || upper == nullptr) {
    return std::nullopt;
  }
  // The values of F16, BF16 and F32 are values of double, and of float.
  const std::optional<double> lower_value = lower->literal().GetAsDouble({});
  const std::optional<double> upper_value = upper->literal().GetAsDouble({});
  if (!lower_value.has_value() || !upper_value.has_value() ||
      !std::isfinite(*lower_value) || !std::isfinite(*upper_value) ||
      !(*lower_value <= *upper_value)) {
    return std::nullopt;
  }
  return HipDnnConvEpilogue::ClampBounds{static_cast<float>(*lower_value),
                                         static_cast<float>(*upper_value)};
}

// Appends `hlo`, a scalar constant or the broadcast of one, to `instructions`
// after its operand, unless it is among them.
void AppendConstantOperand(HloInstruction* hlo,
                           std::vector<HloInstruction*>& instructions) {
  if (hlo->opcode() == HloOpcode::kBroadcast) {
    AppendConstantOperand(hlo->mutable_operand(0), instructions);
  }
  if (!absl::c_linear_search(instructions, hlo)) {
    instructions.push_back(hlo);
  }
}

}  // namespace

std::vector<HloInstruction*> HipDnnConvEpilogue::FusedInstructions() const {
  std::vector<HloInstruction*> instructions;
  if (bias_add != nullptr) {
    instructions.push_back(bias_broadcast);
    instructions.push_back(bias_add);
  }
  for (HloInstruction* operand : activation->operands()) {
    // The operands of the activation other than the one that it is applied
    // to: the zeros of a maximum, the bounds of a clamp.
    if (AsScalarConstant(operand) != nullptr) {
      AppendConstantOperand(operand, instructions);
    }
  }
  instructions.push_back(activation);
  return instructions;
}

std::optional<HipDnnConvEpilogue> MatchHipDnnConvEpilogue(
    const HloInstruction& conv) {
  if (conv.opcode() != HloOpcode::kConvolution || conv.operand_count() != 2 ||
      Cast<HloConvolutionInstruction>(&conv)->convolution_kind() !=
          CONVOLUTION_KIND_FPROP) {
    return std::nullopt;
  }
  const PrimitiveType element_type = conv.shape().element_type();
  if ((element_type != F16 && element_type != BF16 && element_type != F32) ||
      conv.operand(0)->shape().element_type() != element_type ||
      conv.operand(1)->shape().element_type() != element_type) {
    return std::nullopt;
  }

  HipDnnConvEpilogue epilogue;
  // The instruction that the activation is applied to.
  const HloInstruction* activation_operand = &conv;
  HloInstruction* user = OnlyUser(conv);
  if (user != nullptr && user->opcode() == HloOpcode::kAdd) {
    HloInstruction* bias_broadcast = OtherOperand(user, &conv);
    if (bias_broadcast == nullptr || !IsBiasBroadcast(bias_broadcast, conv)) {
      return std::nullopt;
    }
    epilogue.bias_add = user;
    epilogue.bias_broadcast = bias_broadcast;
    epilogue.bias = bias_broadcast->mutable_operand(0);
    activation_operand = user;
    user = OnlyUser(*user);
  }
  if (user == nullptr) {
    return std::nullopt;
  }

  if (user->opcode() == HloOpcode::kMaximum) {
    const HloInstruction* zeros = OtherOperand(user, activation_operand);
    if (zeros == nullptr || zeros->opcode() != HloOpcode::kBroadcast ||
        !IsScalarConstant(zeros->operand(0)) ||
        !zeros->operand(0)->literal().IsAll(0)) {
      return std::nullopt;
    }
  } else if (user->opcode() == HloOpcode::kClamp) {
    if (user->operand(1) != activation_operand) {
      return std::nullopt;
    }
    epilogue.clamp_bounds = MatchClampBounds(user);
    if (!epilogue.clamp_bounds.has_value()) {
      return std::nullopt;
    }
  } else {
    return std::nullopt;
  }
  epilogue.activation = user;
  return epilogue;
}

const HloInstruction* FindDnnGraphInstruction(const HloModule& module) {
  for (const HloComputation* computation : module.computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      if (IsCudnnFusion(*instruction) || IsCustomCallTofMHA(*instruction) ||
          IsCustomCallTofMHAF8(*instruction) ||
          IsCustomCallToBlockScaledDot(*instruction)) {
        return instruction;
      }
    }
  }
  return nullptr;
}

}  // namespace gpu
}  // namespace xla
