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

#include "xla/backends/gpu/hlo/transforms/hipdnn_conv_fusion_delegate.h"

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "xla/backends/gpu/hlo/transforms/conv_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/hipdnn_fusion_utils.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/stream_executor/rocm/hipdnn_graph_spec.pb.h"
#include "xla/stream_executor/rocm/rocm_hipdnn.h"

namespace xla {
namespace gpu {

absl::StatusOr<bool> HipDnnConvFusionDelegate::AcceptFusion(
    HloInstruction* fusion) {
  if (hipdnn_ == nullptr) {
    return false;
  }
  absl::StatusOr<se::gpu::HipDnnGraphSpec> spec =
      HipDnnConvFusionSpec(*Cast<HloFusionInstruction>(fusion));
  if (absl::IsUnimplemented(spec.status())) {
    VLOG(1) << "hipDNN has no graph for fusion " << fusion->name() << ": "
            << spec.status().message();
    return false;
  }
  ABSL_RETURN_IF_ERROR(spec.status());

  se::gpu::HipDnnPlanRequest request;
  request.require_determinism = require_determinism_;
  const absl::StatusOr<se::gpu::HipDnnPlanInfo> plan =
      hipdnn_->Probe(*spec, request);
  if (!plan.ok()) {
    // No engine takes the graph, or hipDNN itself is not usable. Either way
    // MIOpen runs the convolution. Anything else is unexpected, so make it
    // visible, but it is no reason to fail a compilation that has a fallback.
    if (absl::IsUnimplemented(plan.status()) ||
        absl::IsFailedPrecondition(plan.status())) {
      VLOG(1) << "hipDNN does not take fusion " << fusion->name() << " ("
              << spec->name() << "): " << plan.status().message();
    } else {
      LOG(WARNING) << "hipDNN failed to plan fusion " << fusion->name() << " ("
                   << spec->name()
                   << "), so MIOpen runs its convolution: " << plan.status();
    }
    return false;
  }

  ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_config,
                        fusion->backend_config<GpuBackendConfig>());
  gpu_config.mutable_fusion_backend_config()
      ->mutable_cudnn_fusion_config()
      ->set_plan_id(plan->engine_id);
  ABSL_RETURN_IF_ERROR(fusion->set_backend_config(gpu_config));
  ++accepted_fusions_;
  VLOG(1) << "hipDNN takes fusion " << fusion->name() << " (" << spec->name()
          << ") with engine " << plan->engine_name;
  return true;
}

absl::Status HipDnnConvFusionDelegate::ReplaceUnfusedConvolution(
    HloInstruction* conv) {
  ++unfused_convolutions_;
  VLOG(1) << "Convolution " << conv->name() << " goes back to MIOpen";
  return ConvertConvWithKindToCustomCall(conv).status();
}

}  // namespace gpu
}  // namespace xla
