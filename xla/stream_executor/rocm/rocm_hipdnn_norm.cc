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

#include "xla/stream_executor/rocm/rocm_hipdnn_norm.h"

#include <cstdint>
#include <optional>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/rocm/hipdnn_graph_spec.pb.h"
#include "xla/tsl/protobuf/dnn.pb.h"

namespace stream_executor {
namespace gpu {
namespace {

// Appends the tensor of operand `operand_index` to `spec` and returns its
// index.
int AddOperand(HipDnnGraphSpec& spec, absl::string_view name,
               const dnn::TensorDescriptor& descriptor, int operand_index) {
  HipDnnTensorSpec* tensor = spec.add_tensors();
  tensor->set_kind(HipDnnTensorSpec::OPERAND);
  tensor->set_name(name);
  tensor->set_data_type(descriptor.type());
  const std::vector<int64_t> dims = descriptor.dimensions();
  const std::vector<int64_t> strides = descriptor.GetLogicalStrides();
  tensor->mutable_dims()->Add(dims.begin(), dims.end());
  tensor->mutable_strides()->Add(strides.begin(), strides.end());
  tensor->set_operand_index(operand_index);
  return spec.tensors_size() - 1;
}

absl::Status MissingOperand(absl::string_view what) {
  return absl::InvalidArgumentError(
      absl::StrCat("Layer norm is missing its ", what, "."));
}

}  // namespace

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
    const std::optional<dnn::TensorDescriptor>& dbias_descriptor) {
  const int64_t rank = x_descriptor.dimensions().size();
  if (rank < 2) {
    return absl::InvalidArgumentError(
        "Layer norm needs an input of rank 2 or more.");
  }

  HipDnnGraphSpec spec;
  spec.set_io_data_type(x_descriptor.type());
  HipDnnNodeSpec* node = spec.add_nodes();
  node->set_name("layer_norm");
  HipDnnLayerNormSpec* norm = node->mutable_layer_norm();
  // Everything but the first dimension is normalized over.
  norm->set_normalized_dim_count(rank - 1);
  norm->set_x(AddOperand(spec, "x", x_descriptor, 0));
  norm->set_scale(AddOperand(spec, "scale", scale_descriptor, 1));

  if (kind == dnn::LAYER_BWD) {
    if (!dy_descriptor.has_value()) {
      return MissingOperand("output gradient");
    }
    if (!expectation_descriptor.has_value() ||
        !norm_factor_descriptor.has_value()) {
      return MissingOperand("expectation or norm factor");
    }
    if (!dscale_descriptor.has_value() || !dbias_descriptor.has_value()) {
      return MissingOperand("scale or bias gradient");
    }
    spec.set_name("layer_norm_bwd");
    norm->set_kind(HipDnnLayerNormSpec::BWD);
    norm->set_result(AddOperand(spec, "dx", y_or_dx_descriptor, 2));
    norm->set_dy(AddOperand(spec, "dy", *dy_descriptor, 3));
    norm->set_mean(AddOperand(spec, "mean", *expectation_descriptor, 4));
    norm->set_inv_variance(
        AddOperand(spec, "inv_variance", *norm_factor_descriptor, 5));
    norm->set_result_dscale(AddOperand(spec, "dscale", *dscale_descriptor, 6));
    norm->set_result_dbias(AddOperand(spec, "dbias", *dbias_descriptor, 7));
    return spec;
  }

  if (kind != dnn::LAYER_FWD_INFER && kind != dnn::LAYER_FWD_TRAIN) {
    return absl::InvalidArgumentError("Unknown kind of layer norm.");
  }
  if (!bias_descriptor.has_value()) {
    return MissingOperand("bias");
  }
  norm->set_result(AddOperand(spec, "y", y_or_dx_descriptor, 2));
  norm->set_bias(AddOperand(spec, "bias", *bias_descriptor, 3));
  if (kind == dnn::LAYER_FWD_TRAIN) {
    if (!expectation_descriptor.has_value() ||
        !norm_factor_descriptor.has_value()) {
      return MissingOperand("expectation or norm factor");
    }
    spec.set_name("layer_norm_train");
    norm->set_kind(HipDnnLayerNormSpec::FWD_TRAIN);
    norm->set_mean(AddOperand(spec, "mean", *expectation_descriptor, 4));
    norm->set_inv_variance(
        AddOperand(spec, "inv_variance", *norm_factor_descriptor, 5));
  } else {
    spec.set_name("layer_norm_infer");
    norm->set_kind(HipDnnLayerNormSpec::FWD_INFER);
  }

  // hipDNN reads epsilon as a single-precision scalar from host memory.
  HipDnnTensorSpec* epsilon_tensor = spec.add_tensors();
  epsilon_tensor->set_kind(HipDnnTensorSpec::HOST_SCALAR);
  epsilon_tensor->set_name("epsilon");
  epsilon_tensor->set_data_type(dnn::DataType::kFloat);
  for (int i = 0; i < 4; ++i) {
    epsilon_tensor->add_dims(1);
    epsilon_tensor->add_strides(1);
  }
  epsilon_tensor->set_host_scalar(HipDnnTensorSpec::CONSTANT_F32);
  epsilon_tensor->set_constant_f32(static_cast<float>(epsilon));
  norm->set_epsilon(spec.tensors_size() - 1);
  return spec;
}

}  // namespace gpu
}  // namespace stream_executor
