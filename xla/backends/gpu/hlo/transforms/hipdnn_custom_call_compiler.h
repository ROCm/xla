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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_HIPDNN_CUSTOM_CALL_COMPILER_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_HIPDNN_CUSTOM_CALL_COMPILER_H_

#include <utility>

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/stream_executor/rocm/hipdnn_graph_spec.pb.h"
#include "xla/stream_executor/rocm/rocm_hipdnn.h"

namespace xla {
namespace gpu {

// Describes the fused attention custom call `custom_call` (one of the
// __cudnn$fmha targets, forward or backward) as a hipDNN scaled dot-product
// attention graph. The operands of the graph are the operands of the custom
// call followed by its results; the workspace, the last result, is not part of
// the graph.
//
// The custom call has the contract JAX and cuDNN share. Returns an
// Unimplemented error that names the reason for calls hipDNN has no graph for:
// FP8 attention, paged attention, score modifiers and ALiBi masks.
absl::StatusOr<stream_executor::gpu::HipDnnGraphSpec> HipDnnFmhaSpec(
    const HloCustomCallInstruction& custom_call);

// The ROCm counterpart of CuDnnCustomCallCompiler: builds the hipDNN graph of
// every fused attention custom call of a module, gives the call the workspace
// the plan needs, and stores the compiled graph under the fingerprint of the
// call, where CuDnnThunk finds it.
//
// Fused attention has no other implementation on ROCm, so a call hipDNN cannot
// run fails the compilation with an error that says why: hipDNN is disabled or
// unusable, it has no engine for the call, or none that satisfies the
// determinism the module asks for.
//
// hipDNN has several attention engines, and which one is the fastest depends
// on the shapes and the masks of a call. With `measure` the engine of a call
// is chosen by running them, or is the one `cache` has from an earlier
// measurement (see HipDnnPlanRequest::measure); without it, it is the first
// one of hipDNN's heuristic.
class HipDnnCustomCallCompiler : public HloModulePass {
 public:
  // `hipdnn` is the hipDNN of the device the module is compiled for, or the
  // reason there is none.
  HipDnnCustomCallCompiler(absl::StatusOr<se::gpu::HipDnn*> hipdnn,
                           BinaryMap& compilation_results, bool measure = false,
                           se::gpu::HipDnnMeasurementCache cache = {})
      : hipdnn_(std::move(hipdnn)),
        compilation_results_(compilation_results),
        measure_(measure),
        cache_(std::move(cache)) {}

  absl::string_view name() const override {
    return "hipdnn-custom-call-compiler";
  }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  absl::StatusOr<se::gpu::HipDnn*> hipdnn_;
  BinaryMap& compilation_results_;
  const bool measure_;
  const se::gpu::HipDnnMeasurementCache cache_;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_HIPDNN_CUSTOM_CALL_COMPILER_H_
