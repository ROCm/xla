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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_HIPDNN_FMHA_HEAD_DIM_PADDING_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_HIPDNN_FMHA_HEAD_DIM_PADDING_H_

#include <cstdint>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/stream_executor/rocm/rocm_hipdnn.h"

namespace xla {
namespace gpu {

// The head dims a fused attention call with head dim `head_dim` may be padded
// to, smallest first: the next multiple of 8, then the powers of two up to
// 1024.
std::vector<int64_t> HipDnnFmhaPaddedHeadDims(int64_t head_dim);

// Gives fused attention calls a head dim hipDNN has an engine for.
//
// Which head dims hipDNN's attention engines take depends on the engine. On
// the devices this was written with, the backward engines take multiples of
// 8, and the engines that guarantee bit-reproducible results take 64, 128,
// 256 and 512. Fused attention has no other implementation on ROCm, so a call
// none of the engines takes cannot be compiled.
//
// Attention does not change when the head dim of its operands is padded with
// zeros: the scores are sums over the head dim, the padding of the output is
// zero, and so are the gradients that flow into the padding. So for a call
// hipDNN has no engine for (among the deterministic ones, if
// `require_determinism`), this pass asks hipDNN about the same call with a
// larger head dim. If it has an engine for one, the call is replaced by pads
// of the operands that have a head dim, the padded call, and slices of its
// results.
//
// A call that still has no engine is left alone: HipDnnCustomCallCompiler
// reports it. Runs after layout assignment and before fusion.
class HipDnnFmhaHeadDimPadding : public HloModulePass {
 public:
  // `hipdnn` is the hipDNN of the device the module is compiled for.
  HipDnnFmhaHeadDimPadding(se::gpu::HipDnn* hipdnn, bool require_determinism)
      : hipdnn_(hipdnn), require_determinism_(require_determinism) {}

  absl::string_view name() const override {
    return "hipdnn-fmha-head-dim-padding";
  }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  se::gpu::HipDnn* hipdnn_;
  const bool require_determinism_;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_HIPDNN_FMHA_HEAD_DIM_PADDING_H_
