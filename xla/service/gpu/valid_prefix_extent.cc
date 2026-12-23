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

#include "xla/service/gpu/valid_prefix_extent.h"

#include <cstdint>
#include <optional>

#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/shape.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

// Returns the parameter number of the count of a root marker, or nullopt if
// `instruction` is not a marker whose count is a fusion parameter.
std::optional<int64_t> MarkerCountParameter(const HloInstruction& instruction) {
  if (!IsValidPrefixMarker(instruction) ||
      instruction.operand(1)->opcode() != HloOpcode::kParameter) {
    return std::nullopt;
  }
  return instruction.operand(1)->parameter_number();
}

}  // namespace

bool IsValidPrefixMarker(const HloInstruction& instruction) {
  if (!instruction.IsCustomCall(kValidPrefixCallTarget) ||
      instruction.operand_count() != 2) {
    return false;
  }
  const Shape& data_shape = instruction.operand(0)->shape();
  const Shape& count_shape = instruction.operand(1)->shape();
  return data_shape.IsArray() && !data_shape.dimensions().empty() &&
         instruction.shape().IsArray() &&
         instruction.shape().dimensions() == data_shape.dimensions() &&
         instruction.shape().element_type() == data_shape.element_type() &&
         count_shape.IsArray() && count_shape.dimensions().empty() &&
         count_shape.element_type() == S32;
}

std::optional<ValidPrefixExtent> GetValidPrefixExtent(
    const HloInstruction& fusion) {
  if (fusion.opcode() != HloOpcode::kFusion) {
    return std::nullopt;
  }
  const HloInstruction* root = fusion.fused_expression_root();
  if (root->opcode() != HloOpcode::kTuple) {
    std::optional<int64_t> parameter = MarkerCountParameter(*root);
    if (!parameter.has_value()) {
      return std::nullopt;
    }
    return ValidPrefixExtent{*parameter, root->shape().dimensions(0)};
  }

  // The loop emitter derives the position of every result element from the
  // first result, so one guard on rows bounds all results only if they have
  // the same dimensions and the same count.
  std::optional<int64_t> parameter;
  for (const HloInstruction* element : root->operands()) {
    std::optional<int64_t> element_parameter = MarkerCountParameter(*element);
    if (!element_parameter.has_value() ||
        (parameter.has_value() && *parameter != *element_parameter) ||
        element->shape().dimensions() !=
            root->operand(0)->shape().dimensions()) {
      return std::nullopt;
    }
    parameter = element_parameter;
  }
  if (!parameter.has_value()) {
    return std::nullopt;
  }
  return ValidPrefixExtent{*parameter, root->operand(0)->shape().dimensions(0)};
}

}  // namespace xla::gpu
