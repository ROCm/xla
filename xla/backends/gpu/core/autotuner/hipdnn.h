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

#ifndef XLA_BACKENDS_GPU_CORE_AUTOTUNER_HIPDNN_H_
#define XLA_BACKENDS_GPU_CORE_AUTOTUNER_HIPDNN_H_

#include <memory>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xla/backends/core/autotuner/backends.pb.h"
#include "xla/backends/core/autotuner/codegen_backend.h"
#include "xla/backends/gpu/core/autotuner/gpu_codegen_backend.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/service/compiler.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {

// A codegen backend for hipDNN, the graph library of ROCm.
// Determines execution plan id. Requires a ROCm device, hipDNN, and
// --xla_gpu_enable_hipdnn.
// Note: We support hipDNN fusions containing a convolution. This is the
// counterpart of the support of CudnnBackend for cuDNN fusions; the custom
// calls of convolutions belong to MIOpenBackend on ROCm.
//
// A hipDNN fusion is a fusion with a custom call target of "__cudnn$fusion",
// the kind that cuDNN fusions have on CUDA:
// ```
// fusion {
//   p0 = f32[16,16,56,56] parameter(0)
//   p1 = f32[16,16,3,3] parameter(1)
//   ROOT c = f32[16,16,54,54] convolution(p0, p1),
//     window={size=3x3},
//     dim_labels=bf01_oi01->bf01,
//     convolution_kind=fprop
// }

// ENTRY e {
//   p0 = f32[16,16,56,56] parameter(0)
//   p1 = f32[16,16,3,3] parameter(1)
//   ROOT _ = f32[16,16,54,54] fusion(p0, p1), kind=kCustom, calls=fusion,
//     backend_config={"fusion_backend_config": {kind: "__cudnn$fusion"}}
// })";
// ```
//
// The plans of a convolution are the engines of hipDNN that run it: plan 0 is
// the MIOpen engine, plan 1 the deterministic MIOpen engine. With determinism
// required, the plans that are not deterministic remain configs, which do not
// compile. A convolution that is fused with a bias and an activation may have
// no plan left then. FissionBackend with this backend (HIPDNN_FISSION) offers
// the plans of the convolution on its own for every fusion that has more than
// its convolution: it is what runs such a fusion then, and a candidate next to
// the fusion as it is otherwise.

class HipDnnBackend : public GpuCodegenBackend {
 public:
  explicit HipDnnBackend(stream_executor::StreamExecutor* stream_executor,
                         const DebugOptions* debug_options, Compiler* compiler,
                         const Compiler::GpuTargetConfig* target_config)
      : GpuCodegenBackend(autotuner::Backend::HIPDNN, debug_options, compiler,
                          target_config, stream_executor) {}

  absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>>
  GetSupportedConfigs(const HloInstruction& instr) override;

  absl::StatusOr<std::unique_ptr<BackendConfig>> GetDefaultConfig(
      const HloInstruction& instr) override;

  absl::Status ApplyConfig(HloInstruction& instr,
                           const BackendConfig& config) override;

  bool CanProduceWrongResults() const override { return true; }

  // The version of the hipDNN library that is loaded, which loads hipDNN. The
  // device description, where the cuDNN version is, has the version of MIOpen
  // on ROCm.
  std::string version() const override;

  bool IsSupported(const HloInstruction& instr) override;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_CORE_AUTOTUNER_HIPDNN_H_
