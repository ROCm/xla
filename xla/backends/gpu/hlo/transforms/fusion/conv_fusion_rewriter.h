/* Copyright 2025 The OpenXLA Authors.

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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_FUSION_CONV_FUSION_REWRITER_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_FUSION_CONV_FUSION_REWRITER_H_

#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/stream_executor/device_description.h"

namespace xla {
namespace gpu {

// This pass identifies HLO convolution instructions that can be fused with
// their operands (prologue) and users (epilogue) for the cuDNN GPU backend.
//
// It uses a depth-first search (DFS) to explore the graph downstream from
// each convolution, identifying "pointwise" or elementwise operations and
// reductions that are compatible with cuDNN's fusion capabilities.
//
// The rewriter enforces several constraints to ensure the resulting fusion is
// supported by cuDNN:
//   1. All internal operations must be supported pointwise ops.
//   2. Fusions can have a maximum of 2 output tensors.
//   3. If there are 2 outputs, exactly one must be a reduction.
//   4. No cycles may be introduced in the HLO graph by the fusion.
//
// When a compatible subgraph is found, it is replaced with an HloFusion
// instruction. The instruction can be emitted by cuDNN and exectuted using
// cuDNN's graph API.
//
// On ROCm the fusions are run by hipDNN, whose convolution engines fuse a
// narrower epilogue: an optional bias followed by a rectifier (see
// MatchHipDnnConvEpilogue). Everything else about the fusions is the same.

class ConvFusionRewriter : public HloModulePass {
 public:
  // Lets a backend check the fusions against the DNN library of the device
  // before they replace anything, and decide what happens to the convolutions
  // the library does not take.
  class Delegate {
   public:
    virtual ~Delegate() = default;

    // Called with a fusion that is ready to replace a convolution and, if the
    // fusion has more than the convolution in it, its epilogue. Returns
    // whether the library runs it. May change the backend config of the
    // fusion, e.g. to record the execution plan it found. A fusion with an
    // epilogue that is turned down is retried with the convolution alone.
    virtual absl::StatusOr<bool> AcceptFusion(HloInstruction* fusion) = 0;

    // Called with a convolution none of whose fusions was accepted. Replaces
    // it with what runs it instead.
    virtual absl::Status ReplaceUnfusedConvolution(HloInstruction* conv) = 0;
  };

  // `delegate`, if not null, must outlive the pass. Without one every fusion
  // is kept.
  explicit ConvFusionRewriter(const se::DeviceDescription& device_info,
                              Delegate* delegate = nullptr)
      : device_info_(device_info), delegate_(delegate) {}

  absl::string_view name() const override { return "conv-fusion-rewriter"; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  const se::DeviceDescription& device_info_;
  Delegate* delegate_;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_FUSION_CONV_FUSION_REWRITER_H_
