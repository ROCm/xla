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

#include "xla/backends/gpu/hlo/transforms/promote_default_f32_dots.h"

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {

absl::StatusOr<bool> PromoteDefaultF32Dots::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  for (HloComputation* computation :
       module->MakeComputationPostOrder(execution_threads)) {
    for (HloInstruction* instruction : computation->instructions()) {
      if (instruction->opcode() != HloOpcode::kDot ||
          instruction->operand(0)->shape().element_type() != F32 ||
          instruction->operand(1)->shape().element_type() != F32) {
        continue;
      }
      PrecisionConfig* config = instruction->mutable_precision_config();
      if (config->algorithm() != PrecisionConfig::ALG_UNSET ||
          !absl::c_all_of(config->operand_precision(), [](int precision) {
            return precision == PrecisionConfig::DEFAULT;
          })) {
        continue;
      }
      config->mutable_operand_precision()->Clear();
      config->add_operand_precision(PrecisionConfig::HIGH);
      config->add_operand_precision(PrecisionConfig::HIGH);
      changed = true;
    }
  }
  return changed;
}

}  // namespace xla::gpu
