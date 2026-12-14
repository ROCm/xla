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

#include "xla/backends/gpu/hlo/transforms/hipdnn_fusion_planner.h"

#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/hlo/transforms/hipdnn_fusion_utils.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/stream_executor/rocm/hipdnn_graph_spec.pb.h"
#include "xla/stream_executor/rocm/rocm_hipdnn.h"

namespace xla {
namespace gpu {
namespace {

// `status` with what it is about in front of its message.
absl::Status WithContext(const absl::Status& status,
                         const HloInstruction& fusion, absl::string_view what) {
  return absl::Status(
      status.code(),
      absl::StrCat("Fusion ", fusion.name(),
                   " is a DNN-library graph fusion, which hipDNN runs on "
                   "ROCm, but ",
                   what, ": ", status.message(), "\n", fusion.ToString(),
                   "\nComputation:\n",
                   fusion.fused_instructions_computation()->ToString()));
}

}  // namespace

absl::StatusOr<bool> HipDnnFusionPlanner::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    for (HloInstruction* hlo : computation->MakeInstructionPostOrder()) {
      if (!IsCudnnFusion(*hlo)) {
        continue;
      }
      ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_config,
                            hlo->backend_config<GpuBackendConfig>());
      if (gpu_config.fusion_backend_config()
              .cudnn_fusion_config()
              .has_plan_id()) {
        continue;
      }

      // What the fusion computes comes first: if hipDNN has no graph for it,
      // nothing about hipDNN itself can change that.
      const absl::StatusOr<se::gpu::HipDnnGraphSpec> spec =
          HipDnnConvFusionSpec(*Cast<HloFusionInstruction>(hlo));
      if (!spec.ok()) {
        return WithContext(spec.status(), *hlo,
                           "hipDNN has no graph for what it computes");
      }
      if (!hipdnn_.ok()) {
        return WithContext(hipdnn_.status(), *hlo, "hipDNN cannot be used");
      }
      se::gpu::HipDnnPlanRequest request;
      request.require_determinism = require_determinism_;
      request.measure = measure_;
      request.allocator = allocator_;
      request.cache = cache_;
      const absl::StatusOr<se::gpu::HipDnnPlanInfo> plan =
          (*hipdnn_)->Probe(*spec, request);
      if (!plan.ok()) {
        return WithContext(plan.status(), *hlo,
                           "hipDNN has no execution plan for it");
      }

      gpu_config.mutable_fusion_backend_config()
          ->mutable_cudnn_fusion_config()
          ->set_plan_id(plan->engine_id);
      ABSL_RETURN_IF_ERROR(hlo->set_backend_config(gpu_config));
      VLOG(1) << "hipDNN takes fusion " << hlo->name() << " (" << spec->name()
              << ") with engine " << plan->engine_name;
      changed = true;
    }
  }
  return changed;
}

}  // namespace gpu
}  // namespace xla
