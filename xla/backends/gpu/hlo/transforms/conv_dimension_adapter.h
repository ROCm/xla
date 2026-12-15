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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_CONV_DIMENSION_ADAPTER_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_CONV_DIMENSION_ADAPTER_H_

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/log/log.h"
#include "absl/status/statusor.h"
#include "xla/backends/gpu/hlo/transforms/cudnn_fusion_utils.h"
#include "xla/backends/gpu/hlo/utils/conv_utils.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/dnn.h"
#include "xla/tsl/protobuf/dnn.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

// Maps the tensors of a convolution with a convolution kind (see
// ConvKindAssignment) to the dimension order DNN-library graph APIs expect:
// batch, feature, then the spatial dimensions, with the memory layout
// expressed through strides. Shared by the cuDNN and hipDNN graph lowerings.
class ConvDimensionAdapter {
  explicit ConvDimensionAdapter(const HloInstruction& conv,
                                ConvolutionKind convolution_kind,
                                ConvolutionDimensionNumbers dums)
      : conv_(conv), convolution_kind_(convolution_kind), dums_(dums) {}

 public:
  const HloInstruction& conv_;
  ConvolutionKind convolution_kind_;

  static absl::StatusOr<std::optional<ConvDimensionAdapter>> Create(
      const HloFusionInstruction& fusion, const HloComputation& computation) {
    const HloInstruction* maybe_conv = hlo_query::GetFirstInstructionWithOpcode(
        computation, HloOpcode::kConvolution);
    if (maybe_conv == nullptr) {
      VLOG(3) << "Not a Conv fusion.";
      return std::nullopt;
    }
    return Create(*maybe_conv);
  }

  // Creates the adapter of `conv`, a convolution with a convolution kind. The
  // convolution does not have to be inside a fusion.
  static absl::StatusOr<std::optional<ConvDimensionAdapter>> Create(
      const HloInstruction& conv) {
    const HloInstruction* maybe_conv = &conv;
    ConvolutionKind convolution_kind =
        DynCast<HloConvolutionInstruction>(maybe_conv)->convolution_kind();
    if (convolution_kind == CONVOLUTION_KIND_UNSET) {
      LOG(ERROR) << "Conv kind is not set.";
      return std::nullopt;
    }

    ConvolutionDimensionNumbers dnums_for_layout =
        RestoreDimNumber(DynCast<HloConvolutionInstruction>(maybe_conv));

    // make sure input/kernel/output has the same layout
    TF_RET_CHECK(dnums_for_layout.input_batch_dimension() ==
                     dnums_for_layout.kernel_output_feature_dimension() &&
                 dnums_for_layout.kernel_output_feature_dimension() ==
                     dnums_for_layout.output_batch_dimension());
    TF_RET_CHECK(dnums_for_layout.input_feature_dimension() ==
                     dnums_for_layout.kernel_input_feature_dimension() &&
                 dnums_for_layout.kernel_input_feature_dimension() ==
                     dnums_for_layout.output_feature_dimension());
    for (auto i = 0; i < dnums_for_layout.input_spatial_dimensions_size();
         ++i) {
      TF_RET_CHECK(dnums_for_layout.input_spatial_dimensions(i) ==
                       dnums_for_layout.kernel_spatial_dimensions(i) &&
                   dnums_for_layout.kernel_spatial_dimensions(i) ==
                       dnums_for_layout.output_spatial_dimensions(i));
    }
    return ConvDimensionAdapter{*maybe_conv, convolution_kind,
                                dnums_for_layout};
  }

  int64_t HloDimToCudnnDim(int64_t hlo_dim) const {
    if (hlo_dim == dums_.output_batch_dimension()) {
      return 0;  // Batch (N)
    }
    if (hlo_dim == dums_.output_feature_dimension()) {
      return 1;  // Feature / Channel (C)
    }
    int64_t dummy_spatial_dims =
        std::max<int64_t>(0, 2 - dums_.output_spatial_dimensions_size());
    for (int i = 0; i < dums_.output_spatial_dimensions_size(); ++i) {
      if (hlo_dim == dums_.output_spatial_dimensions(i)) {
        return 2 + dummy_spatial_dims + i;  // Spatial dimensions (H, W, ...)
      }
    }
    return -1;
  }

  const HloInstruction* get_broadcast_user(const HloInstruction* hlo) {
    // Trace through single-user chains that preserve the 1D dimensions
    // (e.g. hlo -> elementwise -> ... -> broadcast).
    const HloInstruction* current = hlo;
    while (current->user_count() == 1) {
      const HloInstruction* user = current->users()[0];
      if (user->IsElementwise() &&
          ShapeUtil::SameDimensions(user->shape(), hlo->shape())) {
        current = user;
        continue;
      }
      break;
    }

    auto all_users_are_broadcast =
        !current->users().empty() &&
        absl::c_all_of(current->users(), [](const HloInstruction* u) {
          return u->opcode() == HloOpcode::kBroadcast;
        });
    if (all_users_are_broadcast) {
      return current->users()[0];
    }

    return nullptr;
  };

  std::optional<CudnnTensorLayout> DimensionsAndStrides(
      const HloInstruction& hlo) {
    int64_t spatial_dims =
        std::max<int64_t>(2, dums_.input_spatial_dimensions_size());
    int64_t cudnn_rank = spatial_dims + 2;

    if (ShapeUtil::IsScalar(hlo.shape())) {
      CudnnTensorLayout result;
      result.sizes = std::vector<int64_t>(cudnn_rank, 1);
      result.strides = std::vector<int64_t>(cudnn_rank, 1);
      return result;
    }

    int64_t conv_hlo_rank = dums_.input_spatial_dimensions_size() + 2;
    if (hlo.shape().dimensions().size() < conv_hlo_rank) {
      CudnnTensorLayout result;
      result.sizes = std::vector<int64_t>(cudnn_rank, 1);
      result.strides = std::vector<int64_t>(cudnn_rank, 0);

      // If the parameter is consumed by a broadcast, map its dimensions to the
      // corresponding cuDNN canonical axes (N, C, spatial...).
      if (const HloInstruction* broadcast = get_broadcast_user(&hlo)) {
        const auto& bcast_dims = broadcast->dimensions();
        for (int i = 0; i < bcast_dims.size(); ++i) {
          int64_t cudnn_dim = HloDimToCudnnDim(bcast_dims[i]);
          if (cudnn_dim >= 0 && cudnn_dim < cudnn_rank) {
            result.sizes[cudnn_dim] = hlo.shape().dimensions(i);
            result.strides[cudnn_dim] = 1;
          }
        }
        return result;
      }

      // Fallback for un-broadcasted 1D parameters: assume channel bias [1, C,
      // 1, 1].
      if (hlo.shape().dimensions().size() == 1) {
        result.sizes[1] = hlo.shape().dimensions(0);
        result.strides[1] = 1;
        return result;
      }

      return std::nullopt;
    }
    // Placeholder FP32 data type here, it is not used.
    auto desc = se::dnn::TensorDescriptor::For(
        se::dnn::DataType::kFloat, hlo.shape().dimensions(),
        hlo.shape().layout().minor_to_major());
    // Logical layout and physical layout should be the same after layout
    // assignment.
    std::vector<int64_t> logical_dims = desc.dimensions();
    std::vector<int64_t> logical_strides = desc.GetLogicalStrides();
    // We shouldn't need to know if this hlo is LHS, RHS or Output,
    // they should have same layout after layout assignment. Use input dums
    // here.
    CudnnTensorLayout result;
    result.sizes.push_back(logical_dims[dums_.input_batch_dimension()]);
    result.sizes.push_back(logical_dims[dums_.input_feature_dimension()]);
    result.strides.push_back(logical_strides[dums_.input_batch_dimension()]);
    result.strides.push_back(logical_strides[dums_.input_feature_dimension()]);
    // cuDNN frontend expects tensor rank to be at least 4 (2 spatial dims).
    // Prepend dummy spatial dimensions (e.g. H=1 for 1D convs) so 1D convs
    // are represented as (N, C, 1, W).
    while (result.sizes.size() + dums_.input_spatial_dimensions_size() < 4) {
      result.sizes.push_back(1);
      int64_t dummy_stride = 1;
      if (dums_.input_spatial_dimensions_size() > 0) {
        dummy_stride = logical_strides[dums_.input_spatial_dimensions(0)];
      }
      result.strides.push_back(dummy_stride);
    }
    for (auto i = 0; i < dums_.input_spatial_dimensions_size(); ++i) {
      result.sizes.push_back(logical_dims[dums_.input_spatial_dimensions(i)]);
      result.strides.push_back(
          logical_strides[dums_.input_spatial_dimensions(i)]);
    }
    return result;
  }

 private:
  ConvolutionDimensionNumbers dums_;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_CONV_DIMENSION_ADAPTER_H_
