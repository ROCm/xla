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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_HIPDNN_NORM_PLANNER_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_HIPDNN_NORM_PLANNER_H_

#include "xla/backends/gpu/hlo/transforms/cudnn_norm_rewriter.h"
#include "xla/stream_executor/rocm/rocm_hipdnn.h"

namespace xla {
namespace gpu {

// Returns the planner with which CudnnNormRewriter rewrites layer norms for a
// ROCm device: the layer norms hipDNN has an execution plan for become Custom
// Calls, with the engine of the plan as their algorithm and its workspace as
// their scratch space. A layer norm hipDNN has no plan for, or none that is
// deterministic when `require_determinism` is set, stays what it was.
//
// `hipdnn` must outlive the planner.
CudnnNormRewriter::Planner HipDnnNormPlanner(se::gpu::HipDnn* hipdnn,
                                             bool require_determinism);

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_HIPDNN_NORM_PLANNER_H_
