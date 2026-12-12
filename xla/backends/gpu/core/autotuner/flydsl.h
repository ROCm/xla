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

#ifndef XLA_BACKENDS_GPU_CORE_AUTOTUNER_FLYDSL_H_
#define XLA_BACKENDS_GPU_CORE_AUTOTUNER_FLYDSL_H_

#include <memory>
#include <string>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xla/backends/core/autotuner/backends.pb.h"
#include "xla/backends/core/autotuner/codegen_backend.h"
#include "xla/backends/core/mlir_context_pool.h"
#include "xla/backends/gpu/core/autotuner/gpu_codegen_backend.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/service/compiler.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {

// Offers the kernels that FlyDSL generates to the autotuner (see
// xla/backends/gpu/codegen/flydsl). AMD GPUs only.
//
// It takes the fusions that GemmFusion makes for the Triton GEMM emitter
// (kind "__triton_gemm"), so that the autotuner times FlyDSL against Triton
// and against the BLAS library on the same matrix product. A config is one
// tiling of the product (FlyDslGemmConfig). Applying it turns the fusion into
// one of kind "__flydsl" with that tiling, which is all that the FlyDSL
// emitter needs to generate the kernel.
//
// What it offers is decided by the lowering to Fly IR and not by a list kept
// here: a tiling is offered if the lowering takes it. So this backend follows
// when the lowering learns more kinds of product.
class FlyDslBackend : public GpuCodegenBackend {
 public:
  FlyDslBackend(const DebugOptions* debug_options, Compiler* compiler,
                const Compiler::GpuTargetConfig* target_config,
                MlirContextPool* absl_nonnull mlir_context_pool)
      : GpuCodegenBackend(autotuner::Backend::FLYDSL, debug_options, compiler,
                          target_config),
        mlir_context_pool_(mlir_context_pool) {}

  // The tilings of `instr` that FlyDSL can generate a kernel for, the ones
  // with small tiles first. Empty if `instr` is not a fusion that FlyDSL
  // supports.
  //
  // The order says nothing about speed. It only matters where nothing is
  // timed (xla_gpu_autotune_level=0) and no backend before this one has a
  // config that compiles: the first tiling is used there as it is.
  absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>>
  GetSupportedConfigs(const HloInstruction& instr) override;

  // Turns the GEMM fusion `instr` into a FlyDSL fusion with the tiling of
  // `config`. Fails, and leaves `instr` as it was, if `instr` is not a matrix
  // product that this backend takes or if the tiling is not one that the
  // lowering to Fly IR can take on this device.
  absl::Status ApplyConfig(HloInstruction& instr,
                           const BackendConfig& config) override;

  // A generated kernel is new code, so the autotuner compares its result with
  // a reference and never uses it as the reference.
  bool CanProduceWrongResults() const override { return true; }

  // Part of the key of cached results. Increase it when a change to the
  // lowering or to FlyDSL can change which kernel is best.
  std::string version() const override { return "1"; }

 private:
  // Whether `instr` is a matrix product that this backend may get a tiling
  // for. Says nothing about whether the lowering takes it; that is asked per
  // tiling, in GetSupportedConfigs().
  bool IsSupported(const HloInstruction& instr) override;

  MlirContextPool* absl_nonnull mlir_context_pool_;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_CORE_AUTOTUNER_FLYDSL_H_
