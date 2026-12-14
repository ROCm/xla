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

#include "xla/backends/gpu/codegen/flydsl/fly_ir_compiler.h"

#include <cstdint>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/PassManager.h"
#include "xla/backends/gpu/codegen/flydsl/compilation_pipeline.h"
#include "xla/backends/gpu/target_lowering/amdgpu_backend.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/tsl/framework/mlir/status_scoped_diagnostic_handler.h"

namespace xla::gpu {
namespace {

// Checks that `module` holds one `gpu.module` and that it targets `rocm_cc`.
// FlyDSL's passes pick instructions for the chip of the target, so a module
// built for another chip must not get as far as the GPU.
absl::Status VerifyKernelModule(
    mlir::ModuleOp module,
    const stream_executor::RocmComputeCapability& rocm_cc) {
  std::vector<mlir::gpu::GPUModuleOp> gpu_modules;
  module->walk([&](mlir::gpu::GPUModuleOp gpu_module) {
    gpu_modules.push_back(gpu_module);
  });
  if (gpu_modules.size() != 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Expected one gpu.module of Fly IR kernels, got ", gpu_modules.size()));
  }

  mlir::gpu::GPUModuleOp gpu_module = gpu_modules.front();
  mlir::ArrayAttr targets = gpu_module.getTargetsAttr();
  if (!targets || targets.size() != 1 ||
      !mlir::isa<mlir::ROCDL::ROCDLTargetAttr>(targets[0])) {
    return absl::InvalidArgumentError(
        absl::StrCat("gpu.module @", gpu_module.getName().str(),
                     " must carry exactly one #rocdl.target"));
  }
  const llvm::StringRef chip =
      mlir::cast<mlir::ROCDL::ROCDLTargetAttr>(targets[0]).getChip();
  if (chip != rocm_cc.gfx_version()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "gpu.module @", gpu_module.getName().str(), " targets ", chip.str(),
        ", but the kernels are compiled "
        "for ",
        rocm_cc.gfx_version()));
  }
  return absl::OkStatus();
}

// Reads the code object and the kernel names out of the `gpu.binary` that the
// pipeline left in `module`.
absl::StatusOr<FlyDslBinary> ExtractBinary(mlir::ModuleOp module) {
  std::vector<mlir::gpu::BinaryOp> binaries;
  module->walk([&](mlir::gpu::BinaryOp binary) { binaries.push_back(binary); });
  if (binaries.size() != 1) {
    return absl::InternalError(absl::StrCat(
        "Expected FlyDSL to produce one gpu.binary, got ", binaries.size()));
  }

  mlir::ArrayAttr objects = binaries.front().getObjectsAttr();
  if (objects.size() != 1) {
    return absl::InternalError(absl::StrCat(
        "Expected the gpu.binary to hold one object, got ", objects.size()));
  }
  auto object = mlir::dyn_cast<mlir::gpu::ObjectAttr>(objects[0]);
  if (!object || object.getFormat() != mlir::gpu::CompilationTarget::Binary) {
    return absl::InternalError(
        "The gpu.binary does not hold a linked code object");
  }
  mlir::gpu::KernelTableAttr kernels = object.getKernels();
  if (!kernels || kernels.empty()) {
    return absl::InternalError("The gpu.binary lists no kernels");
  }

  FlyDslBinary result;
  const llvm::StringRef hsaco = object.getObject().getValue();
  result.hsaco.assign(hsaco.bytes_begin(), hsaco.bytes_end());
  for (mlir::gpu::KernelMetadataAttr kernel : kernels) {
    result.kernel_names.push_back(kernel.getName().getValue().str());
  }
  return result;
}

}  // namespace

absl::StatusOr<FlyDslBinary> CompileFlyIr(
    mlir::ModuleOp module,
    const stream_executor::RocmComputeCapability& rocm_cc) {
  ABSL_RETURN_IF_ERROR(VerifyKernelModule(module, rocm_cc));

  mlir::PassManager pm(module->getContext());
  CreateFlyDslPipeline(&pm, rocm_cc);
  tsl::StatusScopedDiagnosticHandler diagnostic_handler(module->getContext());
  absl::Status status;
  {
    // The last pass of the pipeline links the code object with LLD in this
    // process, under a lock of FlyDSL's own. The autotuner compiles Triton
    // kernels on other threads at the same time, and those link with LLD
    // under XLA's lock, so the two would run LLD at once. FlyDSL's pass does
    // not let a caller lock only its link, so the lock is held for the whole
    // pipeline: FlyDSL kernels compile one at a time, and a Triton kernel
    // waits with its link for the FlyDSL kernel that is being compiled.
    absl::MutexLock lock(&amdgpu::InProcessLldMutex());
    status = diagnostic_handler.consumeStatus(pm.run(module));
  }
  if (!status.ok()) {
    return absl::InternalError(absl::StrCat(
        "Failed to compile Fly IR to a GPU binary: ", status.message()));
  }

  return ExtractBinary(module);
}

}  // namespace xla::gpu
