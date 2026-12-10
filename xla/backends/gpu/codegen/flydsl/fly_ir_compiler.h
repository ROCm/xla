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

#ifndef XLA_BACKENDS_GPU_CODEGEN_FLYDSL_FLY_IR_COMPILER_H_
#define XLA_BACKENDS_GPU_CODEGEN_FLYDSL_FLY_IR_COMPILER_H_

#include <cstdint>
#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "mlir/IR/BuiltinOps.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"

namespace xla::gpu {

// The result of compiling a module of Fly IR kernels.
struct FlyDslBinary {
  // A linked HSA code object (HSACO), ready to be loaded as a GPU module.
  std::vector<uint8_t> hsaco;
  // The names of the kernels in `hsaco`, in the order of the Fly IR module.
  std::vector<std::string> kernel_names;
};

// Compiles the Fly IR kernels of `module` for `rocm_cc`, entirely in process.
//
// `module` must hold exactly one `gpu.module`, which carries the target
// returned by GetFlyDslTarget() for `rocm_cc`, and its context must have the
// dialects of RegisterFlyDslDialects() available. The passes rewrite `module`
// in place, so it no longer holds Fly IR afterwards, also on failure.
absl::StatusOr<FlyDslBinary> CompileFlyIr(
    mlir::ModuleOp module,
    const stream_executor::RocmComputeCapability& rocm_cc);

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_CODEGEN_FLYDSL_FLY_IR_COMPILER_H_
