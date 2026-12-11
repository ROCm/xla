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

#ifndef XLA_BACKENDS_GPU_CODEGEN_FLYDSL_XTILE_TO_FLY_H_
#define XLA_BACKENDS_GPU_CODEGEN_FLYDSL_XTILE_TO_FLY_H_

#include <cstdint>
#include <string>

#include "absl/status/statusor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Pass/PassManager.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"

namespace xla::gpu {

// How to launch a kernel that LowerXTileToFly() produced.
struct FlyKernelLaunch {
  std::string kernel_name;
  // The kernel takes one pointer per buffer of the XTile function, in the same
  // order.
  int64_t num_buffers = 0;
  // One block computes one tile of the output.
  int64_t num_blocks = 0;
  int64_t threads_per_block = 0;
};

// Registers the dialects that an XTile module is written in. Together with
// RegisterFlyDslDialects() this is what a context needs to hold an XTile
// module, lower it to Fly IR and compile that.
void RegisterXTileDialects(mlir::DialectRegistry& registry);

// Adds the passes that turn the XTile functions of a `builtin.module` into
// Fly IR kernels for `rocm_cc`: the lowering itself, and the lowering of the
// index computations that it copies.
void CreateXTileToFlyPipeline(
    mlir::OpPassManager* pm,
    const stream_executor::RocmComputeCapability& rocm_cc);

// Lowers `module`, which must hold exactly one `xtile.entry_func`, to a
// module that holds its Fly IR kernel and that CompileFlyIr() accepts.
//
// Only what the `xtile-lower-to-fly` pass supports is lowered. For anything
// else the status is Unimplemented, its message names the operation that is in
// the way, and `module` is left as it was.
absl::StatusOr<FlyKernelLaunch> LowerXTileToFly(
    mlir::ModuleOp module,
    const stream_executor::RocmComputeCapability& rocm_cc);

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_CODEGEN_FLYDSL_XTILE_TO_FLY_H_
