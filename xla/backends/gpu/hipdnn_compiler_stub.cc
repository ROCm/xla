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

// The definitions of hipdnn_compiler.h for a build of XLA without hipDNN.

#include "absl/status/status.h"
#include "xla/backends/gpu/hipdnn_compiler.h"
#include "xla/backends/gpu/hlo/transforms/compiled_cudnn_graph_cache.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/gpu/hipdnn_support_utils.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/stream_executor.h"

namespace xla {
namespace gpu {

namespace {

absl::Status NotBuiltWithHipDnn() {
  return absl::FailedPreconditionError(
      "hipDNN was asked for (--xla_gpu_enable_hipdnn), but this build of XLA "
      "has no support for it: the ROCm toolkit that XLA was built with had no "
      "hipDNN, or one that is older than the hipDNN that XLA needs. Use a "
      "build of XLA with hipDNN, or run without --xla_gpu_enable_hipdnn to "
      "use MIOpen.");
}

}  // namespace

absl::Status CheckHipDnnAvailable(se::StreamExecutor* stream_exec) {
  return NotBuiltWithHipDnn();
}

absl::Status RunHipDnnCompilerPasses(
    HloModule* module, se::StreamExecutor* stream_exec,
    const se::DeviceDescription& gpu_device_info,
    BinaryMap* dnn_compiled_graphs, CompiledCudnnGraphCache* cache) {
  if (FindDnnGraphInstruction(*module) == nullptr) {
    return absl::OkStatus();
  }
  return NotBuiltWithHipDnn();
}

}  // namespace gpu
}  // namespace xla
