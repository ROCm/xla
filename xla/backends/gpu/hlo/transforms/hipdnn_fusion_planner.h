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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_HIPDNN_FUSION_PLANNER_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_HIPDNN_FUSION_PLANNER_H_

#include <utility>

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/rocm/rocm_hipdnn.h"

namespace xla {
namespace gpu {

// Chooses the hipDNN engine of the DNN-library graph fusions a module arrives
// with: fusions that are already in the HLO the compiler is given, for
// example because it was optimized before. (The fusions ConvFusionRewriter
// creates on ROCm get their engine from HipDnnConvFusionDelegate when they
// are created.) The id of the engine becomes the plan of the fusion, which
// is how the rest of the compiler recognizes a fusion that is not autotuned.
//
// On ROCm nothing but hipDNN runs such a fusion, and unlike a convolution
// that has not been fused it has no other form to go back to. So a fusion
// hipDNN does not take fails the compilation, with the reason: hipDNN has no
// graph for what it computes, hipDNN is disabled or cannot be used, or none of
// its engines has an execution plan.
class HipDnnFusionPlanner : public HloModulePass {
 public:
  // `hipdnn` is the hipDNN of the device the module is compiled for, or the
  // reason there is none. It is only looked at for modules that have such
  // fusions. With `measure` the engine of a fusion is the one that runs it
  // fastest, with scratch memory from `allocator` if that is not null and
  // with what `cache` keeps of earlier measurements (see HipDnnPlanRequest);
  // without it, the first one of hipDNN's heuristic.
  HipDnnFusionPlanner(absl::StatusOr<se::gpu::HipDnn*> hipdnn,
                      bool require_determinism, bool measure = false,
                      se::DeviceAddressAllocator* allocator = nullptr,
                      se::gpu::HipDnnMeasurementCache cache = {})
      : hipdnn_(std::move(hipdnn)),
        require_determinism_(require_determinism),
        measure_(measure),
        allocator_(allocator),
        cache_(std::move(cache)) {}

  absl::string_view name() const override { return "hipdnn-fusion-planner"; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  absl::StatusOr<se::gpu::HipDnn*> hipdnn_;
  const bool require_determinism_;
  const bool measure_;
  se::DeviceAddressAllocator* allocator_;
  const se::gpu::HipDnnMeasurementCache cache_;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_HIPDNN_FUSION_PLANNER_H_
