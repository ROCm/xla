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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_HIPDNN_FUSION_UTILS_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_HIPDNN_FUSION_UTILS_H_

#include <optional>
#include <vector>

#include "absl/status/statusor.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/stream_executor/rocm/hipdnn_graph_spec.pb.h"

// What the GPU compiler knows about the graphs hipDNN runs, expressed on HLO
// and on the vendor-neutral graph description. Nothing in here needs hipDNN:
// the description is handed to stream_executor::gpu::HipDnn, which is the only
// place that talks to the library.

namespace xla {
namespace gpu {

// The epilogue hipDNN's convolution engines fuse with a forward convolution:
// an optional bias and a rectifier,
//
//   conv -> [add(conv, broadcast(bias))] -> rectifier
//
// where the rectifier is maximum(x, lo), minimum(maximum(x, lo), hi) or
// clamp(lo, x, hi) with scalar constants, and the bias has one element per
// output feature. The convolution and every instruction of the epilogue but
// the last one have a single user.
struct HipDnnConvEpilogue {
  // The instructions after the convolution, in the order they apply. The last
  // one produces the result of the fused graph.
  std::vector<HloInstruction*> instructions;
  // add(conv, bias_broadcast) or add(bias_broadcast, conv). Null if the
  // convolution has no bias.
  HloInstruction* bias_add = nullptr;
  // The broadcast of the bias to the shape of the convolution. Null if the
  // convolution has no bias.
  HloInstruction* bias_broadcast = nullptr;
  // The rectifier computes min(max(x, lower_clip), upper_clip).
  float lower_clip = 0;
  std::optional<float> upper_clip;

  HloInstruction* result() const { return instructions.back(); }
};

// Returns the epilogue of `conv` that hipDNN can run in one graph with it, or
// nullopt if the users of `conv` do not form one. Works on a convolution in
// any computation, including the computation of a fusion that
// ConvFusionRewriter built from such an epilogue.
std::optional<HipDnnConvEpilogue> MatchHipDnnConvEpilogue(
    const HloInstruction* conv);

// Describes the graph of `fusion`, a convolution fusion ConvFusionRewriter
// built for a ROCm device, for hipDNN. Operand i of the graph is operand i of
// the fusion. Returns an InvalidArgument error for fusions that are not
// convolution fusions and an Unimplemented error for convolution fusions
// hipDNN has no graph for.
//
// Without `with_epilogue` the graph is the one of the fusion ConvFusionRewriter
// builds for the convolution of `fusion` alone: what hipDNN runs if the
// epilogue is left to XLA.
absl::StatusOr<stream_executor::gpu::HipDnnGraphSpec> HipDnnConvFusionSpec(
    const HloFusionInstruction& fusion, bool with_epilogue = true);

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_HIPDNN_FUSION_UTILS_H_
