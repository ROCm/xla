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

#ifndef XLA_BACKENDS_GPU_CODEGEN_FLYDSL_COMPILATION_PIPELINE_H_
#define XLA_BACKENDS_GPU_CODEGEN_FLYDSL_COMPILATION_PIPELINE_H_

#include "absl/status/statusor.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Pass/PassManager.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"

namespace xla::gpu {

// Registers everything that building and compiling Fly IR needs: the Fly
// dialects, the MLIR dialects that Fly IR is written with and lowered through,
// and the interfaces that turn the lowered IR into an AMD GPU binary.
//
// Only what the pipeline below uses is registered, not all of MLIR as FlyDSL's
// own tools do. The lowering to the LLVM dialect converts the ops of every
// dialect that is loaded and has a conversion registered here, so a dialect
// that Fly IR starts to use needs its conversion added here as well.
void RegisterFlyDslDialects(mlir::DialectRegistry& registry);

// Returns the target that a `gpu.module` holding Fly IR kernels must carry to
// be compiled for `rocm_cc`. FlyDSL's passes read the chip from it, so it has
// to be attached before the pipeline runs.
absl::StatusOr<mlir::ROCDL::ROCDLTargetAttr> GetFlyDslTarget(
    mlir::MLIRContext* context,
    const stream_executor::RocmComputeCapability& rocm_cc);

// Adds FlyDSL's compilation pipeline to `pm`. It runs on a `builtin.module`
// and replaces each `gpu.module` of Fly IR kernels with a `gpu.binary` that
// holds one linked HSA code object (HSACO).
void CreateFlyDslPipeline(
    mlir::OpPassManager* pm,
    const stream_executor::RocmComputeCapability& rocm_cc);

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_CODEGEN_FLYDSL_COMPILATION_PIPELINE_H_
