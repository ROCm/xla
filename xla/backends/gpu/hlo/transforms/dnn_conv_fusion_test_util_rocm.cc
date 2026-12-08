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

// The library that runs convolution fusions on ROCm devices: hipDNN, with
// --xla_gpu_enable_hipdnn. Without the flag, and for the convolutions that
// hipDNN does not run, MIOpen runs the custom calls that convolutions are
// rewritten to.

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "xla/backends/core/autotuner/backends.pb.h"
#include "xla/backends/gpu/hlo/transforms/compiled_cudnn_graph_cache.h"
#include "xla/backends/gpu/hlo/transforms/dnn_conv_fusion_test_util.h"
#include "xla/backends/gpu/hlo/transforms/hipdnn_fusion_compiler.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/primitive_util.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/service/hlo.pb.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

absl::string_view DnnConvFusionLibraryName() { return "hipDNN"; }

std::optional<std::string> DnnConvFusionSkipReason(
    const se::DeviceDescription& device_description) {
  // Nothing is skipped for a hipDNN that cannot be used: the tests are built
  // only where XLA is built with hipDNN, and fail if it does not work.
  if (!device_description.gpu_compute_capability().IsRocm()) {
    return "hipDNN runs convolution fusions on ROCm devices only.";
  }
  return std::nullopt;
}

std::optional<std::string> DnnConvFusionUnsupportedReason(
    DnnConvFusionFeature feature) {
  switch (feature) {
    case DnnConvFusionFeature::kConstantOperand:
      return "The engines of hipDNN decline a graph in which an operation "
             "reads a constant, which for them is a tensor that is passed by "
             "value. The only operations with a constant operand that "
             "HipDnnFusionCompiler takes are the ReLU and the clamp of a "
             "forward convolution, which it lowers to an operation without "
             "one; for any other it returns an Unimplemented error, and "
             "ConvFusionRewriter creates no such fusion on ROCm.";
    case DnnConvFusionFeature::kOtherEpilogue:
      return "The engines of hipDNN run a forward convolution with an "
             "optional bias and a ReLU or a clamp, and decline a graph with "
             "any other operation after the convolution "
             "(GRAPH_NOT_SUPPORTED). ConvFusionRewriter creates no such "
             "fusion on ROCm: the operation stays outside of the fusion.";
  }
  return std::nullopt;
}

std::optional<std::string> DnnConvFusionUnsupportedReason(PrimitiveType type) {
  if (type == F16 || type == BF16 || type == F32) {
    return std::nullopt;
  }
  return absl::StrCat(
      "hipDNN runs convolutions of the types f16, bf16 and f32. A "
      "convolution of the type ",
      primitive_util::LowercasePrimitiveTypeName(type),
      " gets no kind on ROCm (IsConvSupportedByHipDnn) and is left to "
      "MIOpen.");
}

void SetDnnConvFusionCompilerDebugOptions(DebugOptions& debug_options) {
  debug_options.set_xla_gpu_enable_hipdnn(true);
}

void SetDnnConvFusionExecutionDebugOptions(DebugOptions& debug_options) {
  debug_options.set_xla_gpu_enable_hipdnn(true);
  // As with cuDNN: the first execution plan that can be built, without
  // autotuning.
  debug_options.set_xla_gpu_autotune_level(0);
  // Only the backends of hipDNN run a convolution: the fusion as it is, or its
  // convolution alone where hipDNN has no plan for the fusion as it is. MIOpen
  // is not among the backends, so a convolution that would need it does not
  // compile. What is not a convolution is compiled by XLA's own emitter.
  debug_options.clear_xla_config_assigner_backends();
  debug_options.add_xla_config_assigner_backends(autotuner::Backend::HIPDNN);
  debug_options.add_xla_config_assigner_backends(
      autotuner::Backend::HIPDNN_FISSION);
  debug_options.add_xla_config_assigner_backends(
      autotuner::Backend::NATIVE_EMITTER);
}

void EnableDnnConvFusion(DebugOptions& debug_options) {
  debug_options.set_xla_gpu_enable_hipdnn(true);
}

std::vector<DnnConvFusionCompilationMode> DnnConvFusionCompilationModes() {
  return {
      // The default of the compiler. The execution plans of a convolution
      // fusion are the engines of hipDNN that run it, of which there are two
      // for a convolution. The autotuner measures them, and for a convolution
      // with a bias or an activation also those of the convolution alone, and
      // takes the fastest.
      {"autotuned", [](DebugOptions& debug_options) {}},
      // Without autotuning the first plan is taken: the engine that is not
      // deterministic (MIOPEN_ENGINE), with the bias and the activation of
      // the convolution where it runs them.
      {"first_plan",
       [](DebugOptions& debug_options) {
         debug_options.set_xla_gpu_autotune_level(0);
       }},
      // With determinism required the plan is the one of the deterministic
      // engine (MIOPEN_ENGINE_DETERMINISTIC), which runs a bias and an
      // activation with few convolutions. Where it does not, they are left to
      // XLA.
      {"deterministic",
       [](DebugOptions& debug_options) {
         debug_options.set_xla_gpu_deterministic_ops(true);
       }},
  };
}

bool ShouldCheckConvolutionsAreDnnConvFusions() { return true; }

absl::Status CheckConvolutionsAreDnnConvFusions(
    const HloModule& optimized_module,
    const std::optional<std::vector<ConvolutionKind>>& expected_kinds) {
  if (!optimized_module.config().debug_options().xla_gpu_enable_hipdnn()) {
    return absl::FailedPreconditionError(
        "The module was compiled without --xla_gpu_enable_hipdnn, so that "
        "hipDNN runs none of its convolutions.");
  }
  // The kinds of the convolutions that hipDNN runs, and the convolutions that
  // something else runs.
  std::vector<ConvolutionKind> kinds;
  std::vector<std::string> not_hipdnn;
  for (const HloComputation* computation : optimized_module.computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      if (IsCudnnFusion(*instruction)) {
        const HloInstruction* conv = hlo_query::GetFirstInstructionWithOpcode(
            *instruction->fused_instructions_computation(),
            HloOpcode::kConvolution);
        if (conv == nullptr) {
          continue;
        }
        const ConvolutionKind kind =
            Cast<HloConvolutionInstruction>(conv)->convolution_kind();
        absl::StatusOr<GpuBackendConfig> config =
            instruction->backend_config<GpuBackendConfig>();
        if (kind == CONVOLUTION_KIND_UNSET) {
          not_hipdnn.push_back(absl::StrCat(
              "the convolution of the hipDNN fusion ", instruction->name(),
              " has no kind: ", conv->ToString()));
        } else if (!config.ok() || !config->fusion_backend_config()
                                        .cudnn_fusion_config()
                                        .has_plan_id()) {
          not_hipdnn.push_back(absl::StrCat(
              "the hipDNN fusion ", instruction->name(),
              " has no execution plan: ", instruction->ToString()));
        } else {
          kinds.push_back(kind);
        }
      } else if (IsCustomCallToDnnConvolution(*instruction)) {
        not_hipdnn.push_back(
            absl::StrCat("MIOpen runs ", instruction->ToString()));
      } else if (instruction->opcode() == HloOpcode::kConvolution &&
                 !(computation->IsFusionComputation() &&
                   IsCudnnFusion(*computation->FusionInstruction()))) {
        not_hipdnn.push_back(absl::StrCat(
            "an emitter of XLA compiles ", instruction->ToString(),
            computation->IsFusionComputation()
                ? absl::StrCat(" of the fusion ",
                               computation->FusionInstruction()->name())
                : ""));
      }
    }
  }
  if (!not_hipdnn.empty()) {
    return absl::InternalError(absl::StrCat(
        "hipDNN does not run every convolution of the module: ",
        absl::StrJoin(not_hipdnn, "; "), "\n", optimized_module.ToString()));
  }
  if (kinds.empty()) {
    return absl::InternalError(
        absl::StrCat("The optimized module has no convolution:\n",
                     optimized_module.ToString()));
  }
  if (expected_kinds.has_value()) {
    std::vector<ConvolutionKind> expected = *expected_kinds;
    std::sort(expected.begin(), expected.end());
    std::sort(kinds.begin(), kinds.end());
    if (kinds != expected) {
      const auto names = [](const std::vector<ConvolutionKind>& kinds) {
        return absl::StrJoin(kinds, ", ",
                             [](std::string* out, ConvolutionKind kind) {
                               absl::StrAppend(out, ConvolutionKind_Name(kind));
                             });
      };
      return absl::InternalError(absl::StrCat(
          "The convolutions of the hipDNN fusions of the module have the "
          "kinds [",
          names(kinds), "] instead of [", names(expected), "]:\n",
          optimized_module.ToString()));
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<bool> CompileDnnConvFusions(
    se::StreamExecutor* absl_nullable stream_exec,
    const se::DeviceDescription& gpu_device_info,
    BinaryMap& compilation_results,
    CompiledCudnnGraphCache* absl_nullable cache, HloModule* module) {
  return HipDnnFusionCompiler(stream_exec, gpu_device_info, compilation_results,
                              cache)
      .Run(module);
}

absl::StatusOr<int> GetDnnConvFusionPlanCount(
    se::dnn::DnnSupport* dnn_support,
    const se::DeviceDescription& gpu_device_info,
    const HloFusionInstruction& fusion) {
  return HipDnnFusionCompiler::GetAvailablePlanCount(dnn_support,
                                                     gpu_device_info, fusion);
}

}  // namespace gpu
}  // namespace xla
