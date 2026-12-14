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
#include <utility>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xla/backends/gpu/hlo/transforms/fusion/conv_fusion_rewriter.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/stream_executor/device_address_allocator.h"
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
//
// With `measure`, the plans are chosen by running them on the device (see
// HipDnnPlanRequest::measure): the engine of a fusion is the fastest one that
// accepts its graph, and a fusion with an epilogue is only kept if hipDNN
// runs it in no more time than it runs the convolution alone plus what the
// epilogue costs as a kernel of XLA's own. hipDNN's engines do not fuse an
// epilogue for free with every convolution: depending on the convolution, the
// fused graph can take several times as long as the convolution. Without
// `measure` nothing is run: the engine is the first one of hipDNN's heuristic
// and an epilogue hipDNN has a plan for is always fused.
class HipDnnConvFusionDelegate : public ConvFusionRewriter::Delegate {
 public:
  // `hipdnn` is null when there is no hipDNN to ask: the compilation has no
  // device, or hipDNN could not be created for it. `allocator`, which may be
  // null, provides the scratch memory of measurements, and `cache` says where
  // they are kept between processes (see HipDnnMeasurementCache).
  HipDnnConvFusionDelegate(
      se::gpu::HipDnn* absl_nullable hipdnn, bool require_determinism,
      bool measure = false,
      se::DeviceAddressAllocator* absl_nullable allocator = nullptr,
      se::gpu::HipDnnMeasurementCache cache = {})
      : hipdnn_(hipdnn),
        require_determinism_(require_determinism),
        measure_(measure),
        allocator_(allocator),
        cache_(std::move(cache)) {}

  absl::StatusOr<bool> AcceptFusion(HloInstruction* fusion) override;

  absl::Status ReplaceUnfusedConvolution(HloInstruction* conv) override;

  // The number of fusions hipDNN took, of convolutions that went back to
  // MIOpen, and of epilogues that were left to XLA because the convolution
  // alone is the faster graph.
  int64_t accepted_fusions() const { return accepted_fusions_; }
  int64_t unfused_convolutions() const { return unfused_convolutions_; }
  int64_t slower_epilogues() const { return slower_epilogues_; }

 private:
  // Whether hipDNN runs `fusion`, whose plan `plan` was measured, in no more
  // time than the convolution of the fusion alone and XLA the epilogue.
  bool EpiloguePaysOff(const HloFusionInstruction& fusion,
                       const se::gpu::HipDnnPlanInfo& plan,
                       const se::gpu::HipDnnPlanRequest& request);

  se::gpu::HipDnn* absl_nullable hipdnn_;
  const bool require_determinism_;
  const bool measure_;
  se::DeviceAddressAllocator* absl_nullable allocator_;
  const se::gpu::HipDnnMeasurementCache cache_;
  int64_t accepted_fusions_ = 0;
  int64_t unfused_convolutions_ = 0;
  int64_t slower_epilogues_ = 0;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_HIPDNN_CONV_FUSION_DELEGATE_H_
