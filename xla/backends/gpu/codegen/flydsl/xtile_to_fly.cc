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

#include "xla/backends/gpu/codegen/flydsl/xtile_to_fly.h"

#include <cstdint>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "llvm/ADT/ArrayRef.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Pass/PassManager.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/backends/gpu/codegen/flydsl/transforms/passes.h"
#include "xla/codegen/emitters/ir/xla_dialect.h"
#include "xla/codegen/emitters/transforms/passes.h"
#include "xla/codegen/xtile/ir/transforms/passes.h"
#include "xla/codegen/xtile/ir/xtile_dialect.h"
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/tsl/framework/mlir/status_scoped_diagnostic_handler.h"

namespace xla::gpu {

void RegisterXTileDialects(mlir::DialectRegistry& registry) {
  // The tensor dialect is not something the lowering supports. XLA uses it to
  // mask partial tiles, and such a module has to parse to be refused. The
  // same goes for the math dialect, which XLA writes exp, tanh and the like
  // with.
  registry.insert<xtile::XTileDialect, XlaDialect,
                  mlir::stablehlo::StablehloDialect, mlir::arith::ArithDialect,
                  mlir::math::MathDialect, mlir::scf::SCFDialect,
                  mlir::tensor::TensorDialect>();
}

namespace {

// The value of the pass option for `load_path`.
std::string ToPassOption(FlyLoadPath load_path) {
  switch (load_path) {
    case FlyLoadPath::kDirect:
      return "direct";
    case FlyLoadPath::kSharedMemory:
      return "shared_memory";
    case FlyLoadPath::kSharedMemoryInterleaved:
      return "shared_memory_interleaved";
  }
  return "direct";
}

}  // namespace

void CreateXTileToFlyPipeline(
    mlir::OpPassManager* pm,
    const stream_executor::RocmComputeCapability& rocm_cc,
    FlyLoadPath load_path) {
  // The elementwise operations that XLA fuses around a product arrive as
  // stablehlo. This turns them into arith operations, as it does for the
  // other backends that compile XTile, so that an operation means the same
  // in every one of them. The lowering to Fly IR takes the arith operations.
  pm->addPass(xtile::createStablehloLowerToArithPass());
  XTileLowerToFlyPassOptions options;
  options.gfx_version_ = rocm_cc.gfx_version();
  options.load_path_ = ToPassOption(load_path);
  pm->addPass(createXTileLowerToFlyPass(options));
  // The kernel keeps XTile's `xla.apply_indexing` ops, which say where a tile
  // starts. This turns them into plain arithmetic.
  pm->addPass(emitters::createSimplifyAffinePass());
}

absl::StatusOr<FlyKernelLaunch> LowerXTileToFly(
    mlir::ModuleOp module,
    const stream_executor::RocmComputeCapability& rocm_cc,
    FlyLoadPath load_path) {
  auto entries = module.getOps<xtile::EntryFuncOp>();
  if (std::distance(entries.begin(), entries.end()) != 1) {
    return absl::InvalidArgumentError(
        "Expected a module with exactly one xtile.entry_func");
  }

  mlir::PassManager pm(module->getContext());
  CreateXTileToFlyPipeline(&pm, rocm_cc, load_path);
  tsl::StatusScopedDiagnosticHandler diagnostic_handler(module->getContext());
  if (absl::Status status = diagnostic_handler.consumeStatus(pm.run(module));
      !status.ok()) {
    return absl::UnimplementedError(
        absl::StrCat("Cannot lower the XTile function to a FlyDSL kernel: ",
                     status.message()));
  }

  std::vector<mlir::gpu::GPUFuncOp> kernels;
  module->walk([&](mlir::gpu::GPUFuncOp kernel) { kernels.push_back(kernel); });
  if (kernels.size() != 1) {
    return absl::InternalError(absl::StrCat(
        "Expected the lowering to produce one kernel, got ", kernels.size()));
  }
  mlir::gpu::GPUFuncOp kernel = kernels.front();
  std::optional<llvm::ArrayRef<int32_t>> block_size =
      kernel.getKnownBlockSize();
  std::optional<llvm::ArrayRef<int32_t>> grid_size = kernel.getKnownGridSize();
  if (!block_size.has_value() || !grid_size.has_value()) {
    return absl::InternalError(
        absl::StrCat("The kernel @", kernel.getName().str(),
                     " does not say how it has to be launched"));
  }

  FlyKernelLaunch launch;
  launch.kernel_name = kernel.getName().str();
  launch.num_buffers = kernel.getNumArguments();
  launch.threads_per_block = (*block_size)[0];
  launch.num_blocks = (*grid_size)[0];
  return launch;
}

}  // namespace xla::gpu
