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

#include "xla/backends/gpu/core/autotuner/hipdnn.h"

#include <memory>

#include "xla/backends/gpu/core/autotuner/cudnn.h"
#include "xla/backends/gpu/core/autotuner/gpu_codegen_backend.h"
#include "xla/service/compiler.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {

std::unique_ptr<GpuCodegenBackend> CreateHipDnnBackend(
    stream_executor::StreamExecutor* stream_executor,
    const DebugOptions* debug_options, Compiler* compiler,
    const Compiler::GpuTargetConfig* target_config) {
  return std::make_unique<CudnnBackend>(stream_executor, debug_options,
                                        compiler, target_config);
}

}  // namespace gpu
}  // namespace xla
