/* Copyright 2023 The OpenXLA Authors.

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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_TOPK_SPLITTER_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_TOPK_SPLITTER_H_

#include <cstddef>
#include <optional>

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/stream_executor/device_description.h"

namespace xla {
namespace gpu {

// Splits large TopK into batches of smaller TopKs, followed by sorting and
// slicing the results of those smaller topks. We consider TopKs to be 'large'
// the last dimension of the TopK is larger than `split_threshold`.
//
// With `gpu_version`, a TopK that `IsTritonTopKCandidate` rejects only because
// its rows do not fit one tile is split instead into a TopK of each chunk of
// a row and a TopK of the chunks' results, both Triton TopK candidates.
class TopKSplitter : public HloModulePass {
 public:
  explicit TopKSplitter(size_t split_threshold = 1024 * 1024)
      : split_threshold_(split_threshold) {}
  explicit TopKSplitter(const se::GpuComputeCapability& gpu_version,
                        size_t split_threshold = 1024 * 1024)
      : split_threshold_(split_threshold), gpu_version_(gpu_version) {}
  absl::string_view name() const override { return "topk-splitter"; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  const size_t split_threshold_;
  const std::optional<se::GpuComputeCapability> gpu_version_;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_TOPK_SPLITTER_H_
