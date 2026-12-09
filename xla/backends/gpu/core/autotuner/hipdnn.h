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

#ifndef XLA_BACKENDS_GPU_CORE_AUTOTUNER_HIPDNN_H_
#define XLA_BACKENDS_GPU_CORE_AUTOTUNER_HIPDNN_H_

#include <memory>

#include "xla/backends/gpu/core/autotuner/gpu_codegen_backend.h"
#include "xla/service/compiler.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {

// Returns the codegen backend that determines the execution plans of cuDNN
// fusions on ROCm devices, where they are compiled with hipDNN: CudnnBackend
// (autotuner::Backend::CUDNN, see cudnn.h), built against hipDNN.
//
// hipDNN is an optional part of a ROCm toolkit. Where XLA is built with a
// toolkit that has none, this returns null (hipdnn_stub.cc).
std::unique_ptr<GpuCodegenBackend> CreateHipDnnBackend(
    stream_executor::StreamExecutor* stream_executor,
    const DebugOptions* debug_options, Compiler* compiler,
    const Compiler::GpuTargetConfig* target_config);

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_CORE_AUTOTUNER_HIPDNN_H_
