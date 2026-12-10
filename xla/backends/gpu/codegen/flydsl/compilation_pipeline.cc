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

#include "xla/backends/gpu/codegen/flydsl/compilation_pipeline.h"

#include <string>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "flydsl/Conversion/FlyToROCDL/FlyToROCDL.h"
#include "flydsl/Dialect/Fly/IR/FlyDialect.h"
#include "flydsl/Dialect/Fly/Transforms/Passes.h"
#include "flydsl/Dialect/FlyROCDL/IR/Dialect.h"
#include "flydsl/Dialect/FlyROCDL/Transforms/Passes.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/GPUCommon/GPUCommonPass.h"
#include "mlir/Conversion/GPUCommon/GPUToLLVM.h"
#include "mlir/Conversion/GPUToROCDL/GPUToROCDLPass.h"
#include "mlir/Conversion/IndexToLLVM/IndexToLLVM.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVM.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVMPass.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Index/IR/IndexDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVM/ROCDL/Target.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/GPU/GPUToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/ROCDL/ROCDLToLLVMIRTranslation.h"
#include "mlir/Transforms/Passes.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"

namespace xla::gpu {
namespace {

// "gfx1250-strict" names a chip whose code generation differs from "gfx1250",
// but MLIR's chipset parser accepts only the "gfxNNNN" part.
constexpr absl::string_view kStrictSuffix = "-strict";

// Returns the target triple that names the chip as its sub-architecture, as
// LLVM's AMDGPU backend expects: "gfx950" gives "amdgpu9.50-amd-amdhsa",
// "gfx90a" gives "amdgpu9.0a-amd-amdhsa" and "gfx1250-strict" gives
// "amdgpu12.50s-amd-amdhsa". The sub-architecture is the chip's digits, split
// before the last two characters.
absl::StatusOr<std::string> GetTargetTriple(absl::string_view gfx_version) {
  absl::string_view arch = gfx_version;
  const bool strict = absl::ConsumeSuffix(&arch, kStrictSuffix);
  bool valid = absl::ConsumePrefix(&arch, "gfx") && arch.size() >= 3;
  for (size_t i = 0; valid && i < arch.size(); ++i) {
    // The last two characters may be letters, as in "gfx90a".
    valid = i + 2 < arch.size() ? absl::ascii_isdigit(arch[i])
                                : absl::ascii_isdigit(arch[i]) ||
                                      absl::ascii_islower(arch[i]);
  }
  if (!valid) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Cannot derive an AMD GPU target triple from the architecture '",
        gfx_version, "'"));
  }
  return absl::StrCat("amdgpu", arch.substr(0, arch.size() - 2), ".",
                      arch.substr(arch.size() - 2), strict ? "s" : "",
                      "-amd-amdhsa");
}

}  // namespace

void RegisterFlyDslDialects(mlir::DialectRegistry& registry) {
  registry.insert<mlir::fly::FlyDialect, mlir::fly_rocdl::FlyROCDLDialect,
                  mlir::arith::ArithDialect, mlir::cf::ControlFlowDialect,
                  mlir::func::FuncDialect, mlir::gpu::GPUDialect,
                  mlir::index::IndexDialect, mlir::LLVM::LLVMDialect,
                  mlir::math::MathDialect, mlir::ROCDL::ROCDLDialect,
                  mlir::scf::SCFDialect, mlir::ub::UBDialect,
                  mlir::vector::VectorDialect>();

  // Lets FlyDSL's passes ask a `#rocdl.target` about its chip.
  mlir::fly_rocdl::registerTargetInfoExternalModels(registry);

  // Conversions to the LLVM dialect. `convert-gpu-to-rocdl` and `gpu-to-llvm`
  // apply the conversion of every loaded dialect that has one.
  mlir::arith::registerConvertArithToLLVMInterface(registry);
  mlir::cf::registerConvertControlFlowToLLVMInterface(registry);
  mlir::registerConvertFuncToLLVMInterface(registry);
  mlir::gpu::registerConvertGpuToLLVMInterface(registry);
  mlir::index::registerConvertIndexToLLVMInterface(registry);
  mlir::registerConvertMathToLLVMInterface(registry);
  mlir::ub::registerConvertUBToLLVMInterface(registry);
  mlir::vector::registerConvertVectorToLLVMInterface(registry);

  // Translation of the LLVM dialect to LLVM IR and from there to AMD GPU
  // code, which `fly-emit-gpu-binary` runs through `gpu-module-to-binary`.
  mlir::registerBuiltinDialectTranslation(registry);
  mlir::registerGPUDialectTranslation(registry);
  mlir::registerLLVMDialectTranslation(registry);
  mlir::registerROCDLDialectTranslation(registry);
  mlir::ROCDL::registerROCDLTargetInterfaceExternalModels(registry);
}

absl::StatusOr<mlir::ROCDL::ROCDLTargetAttr> GetFlyDslTarget(
    mlir::MLIRContext* context,
    const stream_executor::RocmComputeCapability& rocm_cc) {
  const std::string chip = rocm_cc.gfx_version();
  ABSL_ASSIGN_OR_RETURN(std::string triple, GetTargetTriple(chip));
  context->getOrLoadDialect<mlir::ROCDL::ROCDLDialect>();
  // The same target that FlyDSL's Python front end attaches. The triple names
  // the chip because LLVM deprecated AMD GPU code generation without it.
  return mlir::ROCDL::ROCDLTargetAttr::get(
      context, /*optLevel=*/2, triple, chip, /*features=*/"",
      /*abiVersion=*/"600");
}

// Mirrors RocmBackend._pipeline_parts() in
// @flydsl//:python/flydsl/compiler/backends/rocm.py, without its optional
// passes (kernel tracing, resource limit checks, debug info).
void CreateFlyDslPipeline(
    mlir::OpPassManager* pm,
    const stream_executor::RocmComputeCapability& rocm_cc) {
  std::string chipset = rocm_cc.gfx_version();
  if (absl::string_view stripped = chipset;
      absl::ConsumeSuffix(&stripped, kStrictSuffix)) {
    chipset = std::string(stripped);
  }

  // Fly IR to Fly IR: expand composite ops, resolve layouts, and turn
  // register memory into SSA values.
  pm->addPass(mlir::fly::createFlyCanonicalizePass());
  pm->addPass(mlir::fly_rocdl::createFlyROCDLExpandOpsPass());
  pm->addPass(mlir::fly::createFlyLayoutLoweringPass());
  pm->addPass(mlir::fly::createFlyIntSwizzleSimplifyPass());
  pm->addPass(mlir::createCanonicalizerPass());
  pm->addPass(mlir::fly::createFlyConvertAtomCallToSSAFormPass());
  pm->addPass(mlir::fly::createFlyPromoteRegMemToVectorSSAPass());

  // Fly IR to the ROCDL dialect (AMD GPU instructions) and upstream dialects.
  pm->addPass(mlir::createFlyToROCDLConversionPass());
  pm->addPass(mlir::createCanonicalizerPass());

  // Kernels to the LLVM dialect.
  mlir::OpPassManager& gpu_module_pm = pm->nest<mlir::gpu::GPUModuleOp>();
  gpu_module_pm.addPass(mlir::createSCFToControlFlowPass());
  gpu_module_pm.addPass(mlir::createCSEPass());
  gpu_module_pm.addPass(mlir::createConvertROCDLMathOpsPass());
  mlir::ConvertGpuOpsToROCDLOpsOptions gpu_to_rocdl_options;
  gpu_to_rocdl_options.chipset = chipset;
  gpu_to_rocdl_options.indexBitwidth = 0;  // Take it from the data layout.
  gpu_to_rocdl_options.useBarePtrCallConv = true;
  gpu_to_rocdl_options.runtime = mlir::gpu::amd::Runtime::HIP;
  gpu_module_pm.addPass(
      mlir::createConvertGpuOpsToROCDLOps(gpu_to_rocdl_options));
  gpu_module_pm.addPass(mlir::fly_rocdl::createFlyROCDLClusterAttrPass());

  // Whatever is outside of the kernels to the LLVM dialect.
  pm->nest<mlir::func::FuncOp>().addPass(mlir::createSCFToControlFlowPass());
  pm->addPass(mlir::createConvertVectorToLLVMPass());
  mlir::GpuToLLVMConversionPassOptions gpu_to_llvm_options;
  gpu_to_llvm_options.hostBarePtrCallConv = true;
  gpu_to_llvm_options.kernelBarePtrCallConv = true;
  pm->addPass(mlir::createGpuToLLVMConversionPass(gpu_to_llvm_options));
  pm->addPass(mlir::createReconcileUnrealizedCastsPass());

  // LLVM dialect to a linked HSACO: code generation, assembly and the link
  // all happen in process.
  pm->addPass(mlir::createFlyEmitGPUBinaryPass());
}

}  // namespace xla::gpu
