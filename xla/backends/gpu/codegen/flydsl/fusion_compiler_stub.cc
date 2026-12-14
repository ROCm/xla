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

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/codegen/flydsl/fusion_compiler.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/stream_executor/device_description.h"

namespace xla::gpu {

// Stands in for the FlyDSL fusion compiler in builds without ROCm: FlyDSL
// generates kernels for AMD GPUs only and is not built otherwise.
absl::StatusOr<FlyDslKernel> CompileFlyDslFusion(
    mlir::MLIRContext& context,
    const stream_executor::DeviceDescription& device_info,
    const HloFusionInstruction& fusion, absl::string_view kernel_name,
    const xtile::BlockLevelParameters& block_level_parameters,
    FlyDslGemmConfig::LoadPath load_path) {
  return absl::UnimplementedError(
      "The FlyDSL fusion compiler is only available in ROCm builds.");
}

absl::Status CanLowerFlyDslFusion(
    mlir::MLIRContext& context,
    const stream_executor::DeviceDescription& device_info,
    const HloFusionInstruction& fusion,
    const xtile::BlockLevelParameters& block_level_parameters,
    FlyDslGemmConfig::LoadPath load_path) {
  return absl::UnimplementedError(
      "The FlyDSL fusion compiler is only available in ROCm builds.");
}

}  // namespace xla::gpu
