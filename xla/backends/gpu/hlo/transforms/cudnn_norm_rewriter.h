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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_CUDNN_NORM_REWRITER_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_CUDNN_NORM_REWRITER_H_

#include <cstdint>
#include <functional>
#include <optional>

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/shape.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"

namespace xla {
namespace gpu {

// Rewrites norm patterns into Custom Calls to the DNN library of the device:
// cuDNN on CUDA, hipDNN on ROCm. Currently, the forward and backward passes of
// layer norm patterns are implemented.
class CudnnNormRewriter : public HloModulePass {
 public:
  // A layer norm Custom Call the rewriter is about to create, with the shapes
  // of its operands and results.
  struct Request {
    CudnnNormBackendConfig::Kind kind = CudnnNormBackendConfig::LAYER_FWD_INFER;
    // Unused by LAYER_BWD.
    double epsilon = 0;
    // The input, [rows, normalized dimensions...]. The output and the
    // gradients of input and output have its shape.
    Shape x_shape;
    // The scale, [1, normalized dimensions...]. The bias and the gradients of
    // scale and bias have its shape.
    Shape scale_shape;
    // Set for LAYER_FWD_TRAIN and LAYER_BWD: [rows, 1, ...].
    std::optional<Shape> expectation_shape;
    std::optional<Shape> norm_factor_shape;
  };

  // What the DNN library runs a layer norm Custom Call with.
  struct Plan {
    // Identifies the algorithm to the runtime; stored in the backend config.
    int64_t algorithm_id = 0;
    // The size of the scratch space of the Custom Call, in bytes.
    int64_t workspace_size = 0;
  };

  // Returns the plan of the DNN library for `request`, or nullopt if the
  // library does not run it; the layer norm then stays as it is.
  using Planner =
      std::function<absl::StatusOr<std::optional<Plan>>(const Request&)>;

  // Rewrites for cuDNN, which runs layer norm on some architectures and needs
  // scratch space that only depends on the architecture and the shapes.
  explicit CudnnNormRewriter(
      const se::CudaComputeCapability& cuda_compute_capability);

  // Rewrites the layer norms `planner` has a plan for.
  explicit CudnnNormRewriter(Planner planner);

  absl::string_view name() const override { return "norm-rewriter"; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  Planner planner_;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_CUDNN_NORM_REWRITER_H_
