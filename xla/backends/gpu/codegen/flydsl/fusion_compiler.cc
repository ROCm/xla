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

#include "xla/backends/gpu/codegen/flydsl/fusion_compiler.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "xla/backends/gpu/codegen/flydsl/compilation_pipeline.h"
#include "xla/backends/gpu/codegen/flydsl/fly_ir_compiler.h"
#include "xla/backends/gpu/codegen/flydsl/xtile_to_fly.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/codegen/emitters/ir/xla_dialect.h"
#include "xla/codegen/tiling/tiled_hlo.h"
#include "xla/codegen/tiling/tiling_space.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/codegen/xtile/codegen/emitter_helpers.h"
#include "xla/codegen/xtile/codegen/fusion_emitter.h"
#include "xla/codegen/xtile/ir/xtile_dialect.h"
#include "xla/codegen/xtile/tiling_from_block_parameters.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/service/dump.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/tools/hlo_decomposer.h"
#include "xla/xla.pb.h"

namespace xla::gpu {
namespace {

// Makes `context` able to hold an XTile module and what it is lowered to.
void LoadDialects(mlir::MLIRContext& context) {
  // The XTile emitter builds its ops from C++, which needs their dialects
  // loaded and not only registered. The XTile dialect loads the dialects that
  // it is written with (arith, scf, stablehlo, tensor, ...) along with itself.
  // The math dialect is not one of them, and the emitter builds its ops for
  // exp, tanh and the like: without the dialect such an op belongs to none,
  // and the emitter's own check of its module does not survive that.
  context
      .loadDialect<xtile::XTileDialect, XlaDialect, mlir::math::MathDialect>();
  // The passes load the dialects of Fly IR themselves, from this registry.
  mlir::DialectRegistry registry;
  RegisterFlyDslDialects(registry);
  RegisterXTileDialects(registry);
  context.appendDialectRegistry(registry);
}

// Tiles `fusion` and emits it as an XTile function named `fn_name`. These are
// the steps that the Triton emitter takes to get its XTile module, without the
// checks that are about what Triton can compile.
absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> EmitXTile(
    absl::string_view fn_name, const HloFusionInstruction& fusion,
    const stream_executor::DeviceDescription& device_info,
    const xtile::BlockLevelParameters& block_level_parameters,
    mlir::MLIRContext& context) {
  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(&fusion);
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<TilingSpace> tiling_space,
                        TilingSpace::Create(*fusion_adaptor, &context));
  const bool enable_same_shape_multi_output_fusion =
      fusion.GetModule()
          ->config()
          .debug_options()
          .xla_gpu_experimental_enable_same_shape_multi_output_fusion();
  ABSL_ASSIGN_OR_RETURN(llvm::SmallVector<int64_t> tile_sizes,
                        xtile::GetTilingSpaceConcreteSizes(
                            *tiling_space, block_level_parameters,
                            enable_same_shape_multi_output_fusion));
  // The tile sizes as they are. The Triton emitter pads them to powers of two
  // here (xtile::GetPaddedTileSizes()), which Triton needs of its tensors.
  // The lowering to Fly IR takes any tile that its matrix instructions cover,
  // and a tile such as 160x32 is the one that fits some outputs to the
  // device, see the autotuner's FlyDSL backend.
  ABSL_RETURN_IF_ERROR(tiling_space->AssignTileSizes(tile_sizes));
  ABSL_ASSIGN_OR_RETURN(
      TiledHloComputation tiled_computation,
      TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space)));
  tiled_computation.Simplify();
  tiled_computation.SortInstructionsPostOrder();
  return xtile::EmitXTileModule(
      fn_name, fusion, tiled_computation, context,
      /*collective_spec=*/xtile::CollectiveEntrySpec(),
      std::make_optional(device_info.gpu_compute_capability()),
      block_level_parameters.num_tiles_per_pid);
}

std::string ToString(mlir::ModuleOp module) {
  std::string text;
  llvm::raw_string_ostream os(text);
  module.print(os);
  return text;
}

// Says which fusion a failure is about, and keeps its code: callers tell a
// fusion that FlyDSL cannot compile (Unimplemented) from a bug.
absl::Status WithFusion(const absl::Status& status,
                        const HloFusionInstruction& fusion) {
  return absl::Status(status.code(),
                      absl::StrCat("FlyDSL cannot compile the fusion ",
                                   fusion.name(), ": ", status.message()));
}

// What the lowering to Fly IR calls `load_path`.
FlyLoadPath ToFlyLoadPath(FlyDslGemmConfig::LoadPath load_path) {
  switch (load_path) {
    case FlyDslGemmConfig::LOAD_PATH_SHARED_MEMORY:
      return FlyLoadPath::kSharedMemory;
    case FlyDslGemmConfig::LOAD_PATH_SHARED_MEMORY_INTERLEAVED:
      return FlyLoadPath::kSharedMemoryInterleaved;
    default:
      return FlyLoadPath::kDirect;
  }
}

// The Fly IR kernel of a fusion and how to launch it.
struct FlyIr {
  // `OwningOpRef` so that the module is destroyed with this struct; the
  // context it lives in has to outlive it.
  mlir::OwningOpRef<mlir::ModuleOp> module;
  FlyKernelLaunch launch;
};

// The first two steps of CompileFlyDslFusion(): emits `fusion` as XTile and
// lowers that to Fly IR. With `dump_stages`, writes what each step produced
// where the HLO module of the fusion dumps to. CompileFlyDslFusion() adds
// the code object to that.
absl::StatusOr<FlyIr> EmitFlyIr(
    mlir::MLIRContext& context,
    const stream_executor::DeviceDescription& device_info,
    const HloFusionInstruction& fusion, absl::string_view kernel_name,
    const xtile::BlockLevelParameters& block_level_parameters,
    FlyDslGemmConfig::LoadPath load_path, bool dump_stages) {
  const stream_executor::RocmComputeCapability* rocm_cc =
      device_info.gpu_compute_capability().rocm_compute_capability();
  if (rocm_cc == nullptr) {
    return WithFusion(absl::InvalidArgumentError(
                          "FlyDSL generates kernels for AMD GPUs only"),
                      fusion);
  }

  auto dump = [&](absl::string_view suffix, absl::string_view contents) {
    if (dump_stages) {
      DumpToFileInDirOrStdout(*fusion.GetModule(), "",
                              absl::StrCat(fusion.name(), ".", suffix),
                              contents);
    }
  };

  LoadDialects(context);
  absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> xtile_module = EmitXTile(
      kernel_name, fusion, device_info, block_level_parameters, context);
  if (!xtile_module.ok()) {
    return WithFusion(xtile_module.status(), fusion);
  }
  FlyIr fly_ir;
  fly_ir.module = std::move(*xtile_module);
  if (dump_stages) {
    dump("hlo", ExtractInstructionIntoNewModule(fusion)->ToString());
    dump("xtile.mlir", ToString(*fly_ir.module));
  }

  absl::StatusOr<FlyKernelLaunch> launch =
      LowerXTileToFly(*fly_ir.module, *rocm_cc, ToFlyLoadPath(load_path));
  if (!launch.ok()) {
    return WithFusion(launch.status(), fusion);
  }
  fly_ir.launch = std::move(*launch);
  if (dump_stages) {
    dump("fly.mlir", ToString(*fly_ir.module));
  }
  return fly_ir;
}

}  // namespace

absl::StatusOr<FlyDslKernel> CompileFlyDslFusion(
    mlir::MLIRContext& context,
    const stream_executor::DeviceDescription& device_info,
    const HloFusionInstruction& fusion, absl::string_view kernel_name,
    const xtile::BlockLevelParameters& block_level_parameters,
    FlyDslGemmConfig::LoadPath load_path) {
  const HloModule& hlo_module = *fusion.GetModule();
  const bool should_dump =
      DumpingEnabledForHloModule(hlo_module) &&
      DumpingEnabledForEmitter("flydsl-fusion",
                               hlo_module.config().debug_options());
  ABSL_ASSIGN_OR_RETURN(
      FlyIr fly_ir, EmitFlyIr(context, device_info, fusion, kernel_name,
                              block_level_parameters, load_path, should_dump));
  FlyKernelLaunch& launch = fly_ir.launch;

  // EmitFlyIr() checked that the device is an AMD GPU.
  absl::StatusOr<FlyDslBinary> binary = CompileFlyIr(
      *fly_ir.module,
      *device_info.gpu_compute_capability().rocm_compute_capability());
  if (!binary.ok()) {
    return WithFusion(binary.status(), fusion);
  }
  if (binary->kernel_names.size() != 1 ||
      binary->kernel_names.front() != launch.kernel_name ||
      launch.kernel_name != kernel_name) {
    return WithFusion(
        absl::InternalError(absl::StrCat(
            "expected the code object to hold the one kernel ", kernel_name,
            ", but the lowering named its kernel ", launch.kernel_name,
            " and the code object holds ", binary->kernel_names.size())),
        fusion);
  }

  if (should_dump) {
    // The code object, for a disassembler.
    DumpToFileInDirOrStdout(
        hlo_module, "", absl::StrCat(fusion.name(), ".hsaco"),
        absl::string_view(reinterpret_cast<const char*>(binary->hsaco.data()),
                          binary->hsaco.size()));
  }

  FlyDslKernel kernel;
  kernel.name = std::move(launch.kernel_name);
  kernel.launch_dimensions =
      LaunchDimensions(stream_executor::BlockDim(launch.num_blocks),
                       stream_executor::ThreadDim(launch.threads_per_block));
  kernel.num_arguments = launch.num_buffers;
  kernel.binary = std::move(binary->hsaco);
  return kernel;
}

absl::Status CanLowerFlyDslFusion(
    mlir::MLIRContext& context,
    const stream_executor::DeviceDescription& device_info,
    const HloFusionInstruction& fusion,
    const xtile::BlockLevelParameters& block_level_parameters,
    FlyDslGemmConfig::LoadPath load_path) {
  return EmitFlyIr(context, device_info, fusion, /*kernel_name=*/"kernel",
                   block_level_parameters, load_path, /*dump_stages=*/false)
      .status();
}

}  // namespace xla::gpu
