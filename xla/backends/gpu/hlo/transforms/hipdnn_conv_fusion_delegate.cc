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

#include <string>

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "xla/backends/gpu/hlo/transforms/conv_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/hipdnn_fusion_utils.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/shape_util.h"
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
  request.measure = measure_;
  request.allocator = allocator_;
  request.cache = cache_;
  // The plan of a fusion with an epilogue is not always cheap to ask for:
  // with a clamp hipDNN takes tens of times as long to build it as the plan
  // of the convolution. If the fusion and its convolution were measured
  // before, by this process or by one that kept its measurements, they say
  // whether the epilogue is better left to XLA without any plan.
  if (measure_ && spec->nodes_size() > 1) {
    se::gpu::HipDnnPlanRequest remembered = request;
    remembered.remembered_only = true;
    const absl::StatusOr<se::gpu::HipDnnPlanInfo> measured =
        hipdnn_->Probe(*spec, remembered);
    if (measured.ok() && measured->execution_ms.has_value() &&
        !EpiloguePaysOff(*Cast<HloFusionInstruction>(fusion), *measured,
                         remembered)) {
      ++slower_epilogues_;
      return false;
    }
  }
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
  // More than the convolution: an epilogue, which XLA can run as well.
  if (spec->nodes_size() > 1 && plan->execution_ms.has_value() &&
      !EpiloguePaysOff(*Cast<HloFusionInstruction>(fusion), *plan, request)) {
    ++slower_epilogues_;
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

bool HipDnnConvFusionDelegate::EpiloguePaysOff(
    const HloFusionInstruction& fusion, const se::gpu::HipDnnPlanInfo& plan,
    const se::gpu::HipDnnPlanRequest& request) {
  // The alternative: hipDNN runs the convolution, and a kernel of XLA the
  // epilogue. Measuring the convolution here is not wasted if it wins: the
  // rewriter offers it next, and a graph is measured once.
  const absl::StatusOr<se::gpu::HipDnnGraphSpec> conv_spec =
      HipDnnConvFusionSpec(fusion, /*with_epilogue=*/false);
  if (!conv_spec.ok()) {
    return true;
  }
  const absl::StatusOr<se::gpu::HipDnnPlanInfo> conv_plan =
      hipdnn_->Probe(*conv_spec, request);
  if (!conv_plan.ok() || !conv_plan->execution_ms.has_value()) {
    // hipDNN only runs the convolution with its epilogue, or there is nothing
    // to compare with.
    return true;
  }
  // The epilogue reads the result of the convolution and writes its own,
  // elementwise: as a kernel it costs what moving that much data costs. If
  // that cannot be measured it counts as free, which only makes the fusion
  // harder to keep.
  const HloInstruction* conv = hlo_query::GetFirstInstructionWithOpcode(
      *fusion.fused_instructions_computation(), HloOpcode::kConvolution);
  const absl::StatusOr<double> epilogue_ms = hipdnn_->MeasureCopy(
      ShapeUtil::ByteSizeOf(conv->shape()), request.allocator, request.cache);
  const double unfused_ms =
      *conv_plan->execution_ms + (epilogue_ms.ok() ? *epilogue_ms : 0.0);
  const bool pays_off = *plan.execution_ms <= unfused_ms;
  VLOG(1) << "hipDNN runs fusion " << fusion.name() << " in "
          << *plan.execution_ms << " ms (" << plan.engine_name
          << ") and its convolution alone in " << *conv_plan->execution_ms
          << " ms (" << conv_plan->engine_name << "); the epilogue costs "
          << (epilogue_ms.ok() ? absl::StrCat(*epilogue_ms, " ms")
                               : std::string("an unknown time"))
          << " as a kernel of its own: "
          << (pays_off ? "hipDNN runs the epilogue" : "XLA runs the epilogue");
  return pays_off;
}

absl::Status HipDnnConvFusionDelegate::ReplaceUnfusedConvolution(
    HloInstruction* conv) {
  ++unfused_convolutions_;
  VLOG(1) << "Convolution " << conv->name() << " goes back to MIOpen";
  return ConvertConvWithKindToCustomCall(conv).status();
}

}  // namespace gpu
}  // namespace xla
