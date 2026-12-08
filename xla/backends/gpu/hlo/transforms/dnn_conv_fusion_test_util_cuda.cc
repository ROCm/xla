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

// The library that runs convolution fusions on CUDA devices: cuDNN, through
// its graph API.

#include <optional>
#include <string>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/core/autotuner/backends.pb.h"
#include "xla/backends/gpu/hlo/transforms/compiled_cudnn_graph_cache.h"
#include "xla/backends/gpu/hlo/transforms/cudnn_fusion_compiler.h"
#include "xla/backends/gpu/hlo/transforms/dnn_conv_fusion_test_util.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/service/hlo.pb.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

absl::string_view DnnConvFusionLibraryName() { return "cuDNN"; }

std::optional<std::string> DnnConvFusionSkipReason(
    const se::DeviceDescription& device_description) {
  if (!(device_description.cuda_compute_capability().IsAtLeastAmpere() &&
        device_description.dnn_version().major_version() >= 9)) {
    return "cuDNN GEMM fusion is not tested before Ampere / cuDNN 9.";
  }
  return std::nullopt;
}

std::optional<std::string> DnnConvFusionUnsupportedReason(
    DnnConvFusionFeature feature) {
  return std::nullopt;
}

std::optional<std::string> DnnConvFusionUnsupportedReason(PrimitiveType type) {
  return std::nullopt;
}

void SetDnnConvFusionCompilerDebugOptions(DebugOptions& debug_options) {
  // CuDnnFusionCompiler compiles the cuDNN fusions of any module.
}

void SetDnnConvFusionExecutionDebugOptions(DebugOptions& debug_options) {
  // Let this group of tests just use first available plan skipping
  // autotuning.
  debug_options.set_xla_gpu_autotune_level(0);
  debug_options.set_xla_gpu_cudnn_gemm_fusion_level(2);
  // Only run the CuDNN backend.
  debug_options.clear_xla_config_assigner_backends();
  debug_options.add_xla_config_assigner_backends(autotuner::Backend::CUDNN);
}

void EnableDnnConvFusion(DebugOptions& debug_options) {
  debug_options.set_xla_gpu_experimental_enable_conv_fusion(true);
}

std::vector<DnnConvFusionCompilationMode> DnnConvFusionCompilationModes() {
  // The default of the compiler: the autotuner chooses among the execution
  // plans of cuDNN.
  return {{"default", [](DebugOptions& debug_options) {}}};
}

bool ShouldCheckConvolutionsAreDnnConvFusions() { return false; }

absl::Status CheckConvolutionsAreDnnConvFusions(
    const HloModule& optimized_module,
    const std::optional<std::vector<ConvolutionKind>>& expected_kinds) {
  // Not checked on CUDA, see the header.
  return absl::OkStatus();
}

absl::StatusOr<bool> CompileDnnConvFusions(
    se::StreamExecutor* absl_nullable stream_exec,
    const se::DeviceDescription& gpu_device_info,
    BinaryMap& compilation_results,
    CompiledCudnnGraphCache* absl_nullable cache, HloModule* module) {
  return CuDnnFusionCompiler(stream_exec, gpu_device_info, compilation_results,
                             cache)
      .Run(module);
}

absl::StatusOr<int> GetDnnConvFusionPlanCount(
    se::dnn::DnnSupport* dnn_support,
    const se::DeviceDescription& gpu_device_info,
    const HloFusionInstruction& fusion) {
  return CuDnnFusionCompiler::GetAvailablePlanCount(dnn_support,
                                                    gpu_device_info, fusion);
}

}  // namespace gpu
}  // namespace xla
