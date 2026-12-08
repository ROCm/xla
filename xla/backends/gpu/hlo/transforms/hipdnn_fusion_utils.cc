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

#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/literal.h"
#include "xla/service/hlo.pb.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/window_util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

namespace {

// Returns the only user of `hlo` if the value of `hlo` is needed nowhere else,
// and nullptr otherwise.
HloInstruction* OnlyUser(const HloInstruction& hlo) {
  if (hlo.user_count() != 1 || hlo.parent()->root_instruction() == &hlo) {
    return nullptr;
  }
  return hlo.users().front();
}

// Returns the operand of the binary instruction `hlo` that is not `operand`,
// or nullptr if `operand` is not exactly one of the two.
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
// and nullptr otherwise.
const HloInstruction* AsScalarConstant(const HloInstruction* hlo) {
  if (hlo->opcode() == HloOpcode::kBroadcast) {
    hlo = hlo->operand(0);
  }
  return IsScalarConstant(hlo) ? hlo : nullptr;
}

// Returns true if `hlo` broadcasts a rank-1 instruction with one element per
// output feature along the feature dimension of the result of `conv`.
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

// Returns the bounds of the clamp `hlo` if hipDNN can apply them.
std::optional<HipDnnConvEpilogue::ClampBounds> MatchClampBounds(
    const HloInstruction* hlo) {
  const HloInstruction* lower = AsScalarConstant(hlo->operand(0));
  const HloInstruction* upper = AsScalarConstant(hlo->operand(2));
  if (lower == nullptr || upper == nullptr) {
    return std::nullopt;
  }
  // F16, BF16 and F32 values are exactly representable as double and as float.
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

}  // namespace

bool IsHipDnnConvFusionEnabled(const DebugOptions& debug_options,
                               const se::GpuComputeCapability& gpu_version) {
  return gpu_version.IsRocm() && debug_options.xla_gpu_enable_hipdnn();
}

bool IsConvSupportedByHipDnn(const HloInstruction& conv) {
  if (conv.opcode() != HloOpcode::kConvolution || conv.operand_count() != 2) {
    return false;
  }
  // The MIOpen engines of hipDNN convolve F16, BF16 and F32 tensors, and need
  // one type for the operands and the result.
  const PrimitiveType type = conv.shape().element_type();
  if (type != F16 && type != BF16 && type != F32) {
    return false;
  }
  for (const HloInstruction* operand : conv.operands()) {
    if (operand->shape().element_type() != type) {
      return false;
    }
  }
  // hipDNN does not accept tensors without elements.
  if (ShapeUtil::IsZeroElementArray(conv.shape()) ||
      ShapeUtil::IsZeroElementArray(conv.operand(0)->shape()) ||
      ShapeUtil::IsZeroElementArray(conv.operand(1)->shape())) {
    return false;
  }
  const int64_t num_spatial_dimensions =
      conv.convolution_dimension_numbers().input_spatial_dimensions_size();
  if (num_spatial_dimensions < 1 || num_spatial_dimensions > 3) {
    return false;
  }
  // hipDNN computes cross-correlations only.
  return !window_util::HasWindowReversal(conv.window());
}

std::optional<HipDnnConvEpilogue> MatchHipDnnConvEpilogue(
    const HloInstruction& conv) {
  if (!IsConvSupportedByHipDnn(conv) ||
      Cast<HloConvolutionInstruction>(&conv)->convolution_kind() !=
          CONVOLUTION_KIND_FPROP) {
    return std::nullopt;
  }

  HipDnnConvEpilogue epilogue;
  // The instruction the activation is applied to.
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

}  // namespace gpu
}  // namespace xla
