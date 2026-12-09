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

#include "xla/backends/gpu/hipdnn_compiler.h"

#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/hlo/transforms/compiled_cudnn_graph_cache.h"
#include "xla/backends/gpu/hlo/transforms/cudnn_custom_call_compiler.h"
#include "xla/backends/gpu/hlo/transforms/cudnn_fusion_compiler.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/gpu/hipdnn_support_utils.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/rocm/hip_dnn.h"
#include "xla/stream_executor/stream_executor.h"
#include "tsl/profiler/lib/scoped_annotation.h"

namespace xla {
namespace gpu {

absl::Status CheckHipDnnAvailable(se::StreamExecutor* stream_exec) {
  if (stream_exec == nullptr) {
    return absl::UnimplementedError(
        "hipDNN cannot be used without a device: it compiles its graphs on "
        "the device that runs them. Compile on a device, or without "
        "--xla_gpu_enable_hipdnn.");
  }
  return se::gpu::CheckHipDnnAvailable(stream_exec->AsDnn());
}

absl::Status RunHipDnnCompilerPasses(
    HloModule* module, se::StreamExecutor* stream_exec,
    const se::DeviceDescription& gpu_device_info,
    BinaryMap* dnn_compiled_graphs, CompiledCudnnGraphCache* cache) {
  if (FindDnnGraphInstruction(*module) == nullptr) {
    return absl::OkStatus();
  }
  ABSL_RETURN_IF_ERROR(CheckHipDnnAvailable(stream_exec));

  tsl::profiler::ScopedAnnotation annotation([&] {
    return absl::StrFormat("XlaCompileCudnnFusion:#module=%s,program_id=%d#",
                           module->name(), module->unique_id());
  });
  // Stream-annotated calls are wrapped into async computations on the parallel
  // execution thread, and their cuDNN graphs must be compiled as well.
  const absl::flat_hash_set<absl::string_view> execution_threads = {
      HloInstruction::kMainExecutionThread,
      HloInstruction::kParallelExecutionThread};
  CuDnnFusionCompiler fusion_compiler(stream_exec, gpu_device_info,
                                      *dnn_compiled_graphs, cache);
  ABSL_RETURN_IF_ERROR(fusion_compiler.Run(module, execution_threads).status());
  CuDnnCustomCallCompiler call_compiler(stream_exec, gpu_device_info,
                                        *dnn_compiled_graphs);
  return call_compiler.Run(module, execution_threads).status();
}

}  // namespace gpu
}  // namespace xla
