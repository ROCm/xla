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

#ifndef XLA_STREAM_EXECUTOR_ROCM_ROCM_HIPDNN_NORM_H_
#define XLA_STREAM_EXECUTOR_ROCM_ROCM_HIPDNN_NORM_H_

#include <optional>

#include "absl/status/statusor.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/rocm/hipdnn_graph_spec.pb.h"
#include "xla/tsl/protobuf/dnn.pb.h"

namespace stream_executor {
namespace gpu {

// Describes a layer norm, in the form XLA's norm Custom Call and NormThunk
// have it, as a single-node hipDNN graph. Like everything in rocm_hipdnn.h,
// this needs no hipDNN: the compiler uses it to ask whether hipDNN has an
// engine for a layer norm, and the ROCm DNN support uses it to create the
// runner, so both describe the same graph.
//
// The tensors are those of DnnSupport::NormRunnerFromDesc, and the operands of
// the graph are the buffers NormThunk hands to the runner, in its order:
//   forward:  x, scale, y, bias[, expectation, norm_factor]
//   backward: x, scale, dx, dy, expectation, norm_factor, dscale, dbias
// x is [rows, normalized dimensions...], scale and bias [1, normalized
// dimensions...], expectation and norm_factor [rows, 1, ...].
absl::StatusOr<HipDnnGraphSpec> HipDnnLayerNormGraphSpec(
    dnn::NormKind kind, double epsilon,
    const dnn::TensorDescriptor& x_descriptor,
    const dnn::TensorDescriptor& scale_descriptor,
    const dnn::TensorDescriptor& y_or_dx_descriptor,
    const std::optional<dnn::TensorDescriptor>& bias_descriptor,
    const std::optional<dnn::TensorDescriptor>& dy_descriptor,
    const std::optional<dnn::TensorDescriptor>& expectation_descriptor,
    const std::optional<dnn::TensorDescriptor>& norm_factor_descriptor,
    const std::optional<dnn::TensorDescriptor>& dscale_descriptor,
    const std::optional<dnn::TensorDescriptor>& dbias_descriptor);

}  // namespace gpu
}  // namespace stream_executor

#endif  // XLA_STREAM_EXECUTOR_ROCM_ROCM_HIPDNN_NORM_H_
