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

#ifndef XLA_BACKENDS_GPU_CODEGEN_FLYDSL_FUSION_COMPILER_H_
#define XLA_BACKENDS_GPU_CODEGEN_FLYDSL_FUSION_COMPILER_H_

#include <cstdint>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/stream_executor/device_description.h"

namespace xla::gpu {

// A fusion that FlyDSL compiled: the device code, its entry point and how to
// launch it.
struct FlyDslKernel {
  std::string name;
  LaunchDimensions launch_dimensions;
  // The kernel takes this many pointers: one per fusion operand, then one per
  // fusion output.
  int64_t num_arguments = 0;
  // A linked HSA code object (HSACO).
  std::vector<uint8_t> binary;
};

// Compiles `fusion` to a kernel named `kernel_name` for the device of
// `device_info`, entirely in process:
//
//   HLO --tiling, XTile emitter--> XTile --xtile-lower-to-fly--> Fly IR
//       --FlyDSL's passes--> HSACO
//
// The first step is the one the Triton emitter uses, with the tiling that
// `block_level_parameters` describes; the fields that configure Triton's
// compiler are not read. The second step makes the kernel load its tiles the
// way `load_path` says. Only what the lowering to Fly IR supports compiles.
// For anything else the status is Unimplemented and its message names the
// operation that is in the way.
//
// The MLIR module that is built along the way lives in `context` and is
// destroyed before returning.
absl::StatusOr<FlyDslKernel> CompileFlyDslFusion(
    mlir::MLIRContext& context,
    const stream_executor::DeviceDescription& device_info,
    const HloFusionInstruction& fusion, absl::string_view kernel_name,
    const xtile::BlockLevelParameters& block_level_parameters,
    FlyDslGemmConfig::LoadPath load_path);

// Tells whether CompileFlyDslFusion() can generate the kernel of `fusion`
// with this tiling and load path, without generating device code: it takes
// the steps up to and including the lowering to Fly IR, which is where a
// fusion that is not supported is refused. Returns the status that
// CompileFlyDslFusion() would fail with, Unimplemented for a fusion that the
// lowering does not support.
//
// This is how the autotuner finds out which fusions it can offer to FlyDSL.
absl::Status CanLowerFlyDslFusion(
    mlir::MLIRContext& context,
    const stream_executor::DeviceDescription& device_info,
    const HloFusionInstruction& fusion,
    const xtile::BlockLevelParameters& block_level_parameters,
    FlyDslGemmConfig::LoadPath load_path);

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_CODEGEN_FLYDSL_FUSION_COMPILER_H_
