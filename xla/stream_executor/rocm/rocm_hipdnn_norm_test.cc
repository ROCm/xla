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

#include <optional>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/rocm/hipdnn_graph_spec.pb.h"
#include "xla/tsl/protobuf/dnn.pb.h"
#include "xla/tsl/util/proto/proto_matchers.h"

namespace stream_executor::gpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::tsl::proto_testing::EqualsProto;

// The tensors of a layer norm over the last dimension of a [6, 16] input, the
// way XLA's norm Custom Call shapes them.
dnn::TensorDescriptor X(dnn::DataType type = dnn::DataType::kFloat) {
  return dnn::TensorDescriptor::For(type, {6, 16, 1, 1}, {3, 2, 1, 0});
}
dnn::TensorDescriptor Scale(dnn::DataType type = dnn::DataType::kFloat) {
  return dnn::TensorDescriptor::For(type, {1, 16, 1, 1}, {3, 2, 1, 0});
}
dnn::TensorDescriptor PerRow() {
  return dnn::TensorDescriptor::For(dnn::DataType::kFloat, {6, 1, 1, 1},
                                    {3, 2, 1, 0});
}

TEST(HipDnnLayerNormGraphSpecTest, Inference) {
  // Operands in the order NormThunk passes them: x, scale, y, bias. Epsilon is
  // a constant hipDNN reads from host memory.
  EXPECT_THAT(
      HipDnnLayerNormGraphSpec(dnn::LAYER_FWD_INFER, 0.001, X(), Scale(), X(),
                               Scale(), std::nullopt, std::nullopt,
                               std::nullopt, std::nullopt, std::nullopt),
      IsOkAndHolds(EqualsProto(R"pb(
        name: "layer_norm_infer"
        tensors {
          kind: OPERAND
          name: "x"
          dims: [ 6, 16, 1, 1 ]
          strides: [ 16, 1, 1, 1 ]
          operand_index: 0
        }
        tensors {
          kind: OPERAND
          name: "scale"
          dims: [ 1, 16, 1, 1 ]
          strides: [ 16, 1, 1, 1 ]
          operand_index: 1
        }
        tensors {
          kind: OPERAND
          name: "y"
          dims: [ 6, 16, 1, 1 ]
          strides: [ 16, 1, 1, 1 ]
          operand_index: 2
        }
        tensors {
          kind: OPERAND
          name: "bias"
          dims: [ 1, 16, 1, 1 ]
          strides: [ 16, 1, 1, 1 ]
          operand_index: 3
        }
        tensors {
          kind: HOST_SCALAR
          name: "epsilon"
          dims: [ 1, 1, 1, 1 ]
          strides: [ 1, 1, 1, 1 ]
          host_scalar: CONSTANT_F32
          constant_f32: 0.001
        }
        nodes {
          name: "layer_norm"
          layer_norm {
            kind: FWD_INFER
            x: 0
            scale: 1
            bias: 3
            epsilon: 4
            result: 2
            normalized_dim_count: 3
          }
        }
      )pb")));
}

TEST(HipDnnLayerNormGraphSpecTest, Training) {
  ASSERT_OK_AND_ASSIGN(const HipDnnGraphSpec spec,
                       HipDnnLayerNormGraphSpec(
                           dnn::LAYER_FWD_TRAIN, 0.001, X(dnn::DataType::kBF16),
                           Scale(dnn::DataType::kBF16), X(dnn::DataType::kBF16),
                           Scale(dnn::DataType::kBF16), std::nullopt, PerRow(),
                           PerRow(), std::nullopt, std::nullopt));
  EXPECT_EQ(spec.name(), "layer_norm_train");
  EXPECT_EQ(spec.io_data_type(), dnn::DataType::kBF16);
  const HipDnnLayerNormSpec& norm = spec.nodes(0).layer_norm();
  EXPECT_EQ(norm.kind(), HipDnnLayerNormSpec::FWD_TRAIN);
  // The expectation and the norm factor follow the bias.
  EXPECT_EQ(spec.tensors(norm.mean()).operand_index(), 4);
  EXPECT_THAT(spec.tensors(norm.mean()).dims(), ElementsAre(6, 1, 1, 1));
  EXPECT_EQ(spec.tensors(norm.inv_variance()).operand_index(), 5);
  EXPECT_TRUE(norm.has_epsilon());
}

TEST(HipDnnLayerNormGraphSpecTest, Backward) {
  // Operands: x, scale, dx, dy, expectation, norm factor, dscale, dbias. The
  // gradient needs no epsilon.
  ASSERT_OK_AND_ASSIGN(const HipDnnGraphSpec spec,
                       HipDnnLayerNormGraphSpec(
                           dnn::LAYER_BWD, 0, X(), Scale(), X(), std::nullopt,
                           X(), PerRow(), PerRow(), Scale(), Scale()));
  EXPECT_EQ(spec.name(), "layer_norm_bwd");
  const HipDnnLayerNormSpec& norm = spec.nodes(0).layer_norm();
  EXPECT_EQ(norm.kind(), HipDnnLayerNormSpec::BWD);
  EXPECT_EQ(spec.tensors(norm.x()).operand_index(), 0);
  EXPECT_EQ(spec.tensors(norm.scale()).operand_index(), 1);
  EXPECT_EQ(spec.tensors(norm.result()).operand_index(), 2);
  EXPECT_EQ(spec.tensors(norm.result()).name(), "dx");
  EXPECT_EQ(spec.tensors(norm.dy()).operand_index(), 3);
  EXPECT_EQ(spec.tensors(norm.mean()).operand_index(), 4);
  EXPECT_EQ(spec.tensors(norm.inv_variance()).operand_index(), 5);
  EXPECT_EQ(spec.tensors(norm.result_dscale()).operand_index(), 6);
  EXPECT_EQ(spec.tensors(norm.result_dbias()).operand_index(), 7);
  EXPECT_FALSE(norm.has_epsilon());
  EXPECT_FALSE(norm.has_bias());
  EXPECT_EQ(spec.tensors_size(), 8);
}

TEST(HipDnnLayerNormGraphSpecTest, NormalizesOverEveryDimensionButTheFirst) {
  const dnn::TensorDescriptor x = dnn::TensorDescriptor::For(
      dnn::DataType::kFloat, {6, 4, 8, 2, 1}, {4, 3, 2, 1, 0});
  const dnn::TensorDescriptor scale = dnn::TensorDescriptor::For(
      dnn::DataType::kFloat, {1, 4, 8, 2, 1}, {4, 3, 2, 1, 0});
  ASSERT_OK_AND_ASSIGN(
      const HipDnnGraphSpec spec,
      HipDnnLayerNormGraphSpec(dnn::LAYER_FWD_INFER, 1e-5, x, scale, x, scale,
                               std::nullopt, std::nullopt, std::nullopt,
                               std::nullopt, std::nullopt));
  EXPECT_EQ(spec.nodes(0).layer_norm().normalized_dim_count(), 4);
  EXPECT_THAT(spec.tensors(0).strides(), ElementsAre(64, 16, 2, 1, 1));
}

TEST(HipDnnLayerNormGraphSpecTest, MissingOperandsAreErrors) {
  EXPECT_THAT(
      HipDnnLayerNormGraphSpec(dnn::LAYER_FWD_INFER, 0.001, X(), Scale(), X(),
                               std::nullopt, std::nullopt, std::nullopt,
                               std::nullopt, std::nullopt, std::nullopt),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("bias")));
  EXPECT_THAT(
      HipDnnLayerNormGraphSpec(dnn::LAYER_FWD_TRAIN, 0.001, X(), Scale(), X(),
                               Scale(), std::nullopt, PerRow(), std::nullopt,
                               std::nullopt, std::nullopt),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("norm factor")));
  EXPECT_THAT(HipDnnLayerNormGraphSpec(dnn::LAYER_BWD, 0, X(), Scale(), X(),
                                       std::nullopt, std::nullopt, PerRow(),
                                       PerRow(), Scale(), Scale()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("output gradient")));
}

}  // namespace
}  // namespace stream_executor::gpu
