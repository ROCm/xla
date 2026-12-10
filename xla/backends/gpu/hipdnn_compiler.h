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

#ifndef XLA_BACKENDS_GPU_HIPDNN_COMPILER_H_
#define XLA_BACKENDS_GPU_HIPDNN_COMPILER_H_

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "xla/backends/gpu/hlo/transforms/compiled_cudnn_graph_cache.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/stream_executor.h"

// The part of the AMD GPU compiler that needs hipDNN.
//
// hipDNN is an optional part of a ROCm toolkit. Where XLA is built with a
// toolkit that has it, these functions are defined on top of the passes that
// compile cuDNN fusions and cuDNN custom calls, built against hipDNN
// (hipdnn_compiler.cc). Where it is built with a toolkit that has none, they
// are defined to report that (hipdnn_compiler_stub.cc), so that the compiler
// itself is the same in both.

namespace xla {
namespace gpu {

// Returns OK if hipDNN can be used to compile for the device of `stream_exec`
// and to run on it, and otherwise an error that tells a user who asked for
// hipDNN why not and what to do about it. Loads hipDNN if it is not loaded.
absl::Status CheckHipDnnAvailable(
    se::StreamExecutor* absl_nullable stream_exec);

// Compiles the cuDNN fusions and the cuDNN custom calls of `module` with
// hipDNN, and adds the serialized graphs to `dnn_compiled_graphs`: what
// NVPTXCompiler::RunCudnnCompilerPasses() does with cuDNN. Needs hipDNN, and
// a device, only for a module that has such instructions.
absl::Status RunHipDnnCompilerPasses(
    HloModule* module, se::StreamExecutor* absl_nullable stream_exec,
    const se::DeviceDescription& gpu_device_info,
    BinaryMap* dnn_compiled_graphs,
    CompiledCudnnGraphCache* absl_nullable cache);

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HIPDNN_COMPILER_H_
