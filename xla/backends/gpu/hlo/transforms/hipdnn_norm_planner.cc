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

#include "xla/backends/gpu/hlo/transforms/hipdnn_norm_planner.h"

#include <optional>

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "xla/backends/gpu/hlo/transforms/cudnn_norm_rewriter.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/stream_executor_util.h"
#include "xla/shape.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/rocm/hipdnn_graph_spec.pb.h"
#include "xla/stream_executor/rocm/rocm_hipdnn.h"
#include "xla/stream_executor/rocm/rocm_hipdnn_norm.h"
#include "xla/tsl/protobuf/dnn.pb.h"
#include "xla/util.h"

namespace xla {
namespace gpu {
namespace {

// The descriptor NormThunk creates for a tensor of this shape.
absl::StatusOr<se::dnn::TensorDescriptor> TensorDescriptorFor(
    const Shape& shape) {
  ABSL_ASSIGN_OR_RETURN(const se::dnn::DataType type,
                        GetDNNDataTypeFromPrimitiveType(shape.element_type()));
  return se::dnn::TensorDescriptor::For(type, shape.dimensions(),
                                        shape.layout().minor_to_major());
}

absl::StatusOr<std::optional<se::dnn::TensorDescriptor>> TensorDescriptorFor(
    const std::optional<Shape>& shape) {
  if (!shape.has_value()) {
    return std::nullopt;
  }
  ABSL_ASSIGN_OR_RETURN(se::dnn::TensorDescriptor descriptor,
                        TensorDescriptorFor(*shape));
  return descriptor;
}

absl::StatusOr<std::optional<CudnnNormRewriter::Plan>> PlanLayerNorm(
    se::gpu::HipDnn* hipdnn, bool require_determinism,
    const CudnnNormRewriter::Request& request) {
  se::dnn::NormKind kind;
  switch (request.kind) {
    case CudnnNormBackendConfig::LAYER_FWD_INFER:
      kind = se::dnn::LAYER_FWD_INFER;
      break;
    case CudnnNormBackendConfig::LAYER_FWD_TRAIN:
      kind = se::dnn::LAYER_FWD_TRAIN;
      break;
    case CudnnNormBackendConfig::LAYER_BWD:
      kind = se::dnn::LAYER_BWD;
      break;
    default:
      return InvalidArgument("Unknown kind of layer norm.");
  }
  const bool backward = kind == se::dnn::LAYER_BWD;
  ABSL_ASSIGN_OR_RETURN(const se::dnn::TensorDescriptor x,
                        TensorDescriptorFor(request.x_shape));
  ABSL_ASSIGN_OR_RETURN(const se::dnn::TensorDescriptor scale,
                        TensorDescriptorFor(request.scale_shape));
  ABSL_ASSIGN_OR_RETURN(
      const std::optional<se::dnn::TensorDescriptor> expectation,
      TensorDescriptorFor(request.expectation_shape));
  ABSL_ASSIGN_OR_RETURN(
      const std::optional<se::dnn::TensorDescriptor> norm_factor,
      TensorDescriptorFor(request.norm_factor_shape));
  // The same graph the ROCm DNN support builds for the Custom Call when the
  // executable runs: the output and the gradients of input and output have
  // the shape of the input, the bias and the gradients of scale and bias that
  // of the scale.
  ABSL_ASSIGN_OR_RETURN(
      const se::gpu::HipDnnGraphSpec spec,
      se::gpu::HipDnnLayerNormGraphSpec(
          kind, request.epsilon, x, scale, /*y_or_dx_descriptor=*/x,
          /*bias_descriptor=*/backward ? std::nullopt : std::optional(scale),
          /*dy_descriptor=*/backward ? std::optional(x) : std::nullopt,
          expectation, norm_factor,
          /*dscale_descriptor=*/backward ? std::optional(scale) : std::nullopt,
          /*dbias_descriptor=*/backward ? std::optional(scale) : std::nullopt));
  se::gpu::HipDnnPlanRequest plan_request;
  plan_request.require_determinism = require_determinism;
  const absl::StatusOr<se::gpu::HipDnnPlanInfo> plan =
      hipdnn->Probe(spec, plan_request);
  if (!plan.ok()) {
    // The layer norm keeps running as the operations it is written with.
    VLOG(1) << "hipDNN does not take " << spec.name() << ": "
            << plan.status().message();
    return std::nullopt;
  }
  VLOG(1) << "hipDNN takes " << spec.name() << " with engine "
          << plan->engine_name;
  return CudnnNormRewriter::Plan{plan->engine_id, plan->workspace_size};
}

}  // namespace

CudnnNormRewriter::Planner HipDnnNormPlanner(se::gpu::HipDnn* hipdnn,
                                             bool require_determinism) {
  return
      [hipdnn, require_determinism](const CudnnNormRewriter::Request& request) {
        return PlanLayerNorm(hipdnn, require_determinism, request);
      };
}

}  // namespace gpu
}  // namespace xla
