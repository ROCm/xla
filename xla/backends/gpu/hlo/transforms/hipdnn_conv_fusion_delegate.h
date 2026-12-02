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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_HIPDNN_CONV_FUSION_DELEGATE_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_HIPDNN_CONV_FUSION_DELEGATE_H_

#include <cstdint>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xla/backends/gpu/hlo/transforms/fusion/conv_fusion_rewriter.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/stream_executor/rocm/rocm_hipdnn.h"

namespace xla {
namespace gpu {

// Decides for ConvFusionRewriter which convolution fusions hipDNN runs on a
// ROCm device.
//
// A fusion is kept if hipDNN has an engine that builds an execution plan for
// its graph, honoring the determinism the module asks for; the id of the
// engine is recorded as the plan of the fusion. A convolution hipDNN has no
// plan for, with or without its epilogue, goes back to the convolution custom
// calls MIOpen runs, exactly as if ConvRewriter had lowered it. That is also
// what happens to every convolution when hipDNN cannot be used at all.
class HipDnnConvFusionDelegate : public ConvFusionRewriter::Delegate {
 public:
  // `hipdnn` is null when there is no hipDNN to ask: the compilation has no
  // device, or hipDNN could not be created for it.
  HipDnnConvFusionDelegate(se::gpu::HipDnn* absl_nullable hipdnn,
                           bool require_determinism)
      : hipdnn_(hipdnn), require_determinism_(require_determinism) {}

  absl::StatusOr<bool> AcceptFusion(HloInstruction* fusion) override;

  absl::Status ReplaceUnfusedConvolution(HloInstruction* conv) override;

  // The number of fusions hipDNN took and of convolutions that went back to
  // MIOpen.
  int64_t accepted_fusions() const { return accepted_fusions_; }
  int64_t unfused_convolutions() const { return unfused_convolutions_; }

 private:
  se::gpu::HipDnn* absl_nullable hipdnn_;
  const bool require_determinism_;
  int64_t accepted_fusions_ = 0;
  int64_t unfused_convolutions_ = 0;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_HIPDNN_CONV_FUSION_DELEGATE_H_
