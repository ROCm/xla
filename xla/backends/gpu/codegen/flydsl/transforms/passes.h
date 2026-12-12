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

#ifndef XLA_BACKENDS_GPU_CODEGEN_FLYDSL_TRANSFORMS_PASSES_H_
#define XLA_BACKENDS_GPU_CODEGEN_FLYDSL_TRANSFORMS_PASSES_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "mlir/Pass/Pass.h"  // IWYU pragma: keep
#include "xla/stream_executor/rocm/rocm_compute_capability.h"

namespace xla::gpu {

#define GEN_PASS_DECL
#include "xla/backends/gpu/codegen/flydsl/transforms/passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "xla/backends/gpu/codegen/flydsl/transforms/passes.h.inc"

// What the tiles of a matrix product C[M,N] = A * B over K have to be a
// multiple of for `xtile-lower-to-fly` to lower it: a tile of C of m x n, and
// k of K per iteration of the loop. This is what the matrix instructions of a
// block cover together in one step.
struct FlyGemmTileUnit {
  int64_t m = 0;
  int64_t n = 0;
  int64_t k = 0;
};

// Returns the unit for products of f32 matrices on `rocm_cc`, or nullopt if
// the pass has no rule for them on that chip. Whoever picks the tiling of a
// fusion for FlyDSL has to pick multiples of this.
std::optional<FlyGemmTileUnit> GetF32GemmTileUnit(
    const stream_executor::RocmComputeCapability& rocm_cc);

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_CODEGEN_FLYDSL_TRANSFORMS_PASSES_H_
