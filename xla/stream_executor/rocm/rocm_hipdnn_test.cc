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

#include "xla/stream_executor/rocm/rocm_hipdnn.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_address_handle.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/rocm/hipdnn_graph_spec.pb.h"
#include "xla/stream_executor/rocm/rocm_dnn_hipdnn.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/protobuf/dnn.pb.h"

namespace stream_executor::gpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;

std::vector<int64_t> PackedStrides(const std::vector<int64_t>& dims) {
  std::vector<int64_t> strides(dims.size(), 1);
  for (int i = static_cast<int>(dims.size()) - 2; i >= 0; --i) {
    strides[i] = strides[i + 1] * dims[i + 1];
  }
  return strides;
}

int64_t Volume(const std::vector<int64_t>& dims) {
  int64_t volume = 1;
  for (int64_t dim : dims) {
    volume *= dim;
  }
  return volume;
}

// Appends a packed tensor to `spec` and returns its index.
int AddTensor(HipDnnGraphSpec& spec, const std::string& name,
              HipDnnTensorSpec::Kind kind, const std::vector<int64_t>& dims,
              int operand_index = 0,
              dnn::DataType type = dnn::DataType::kFloat) {
  HipDnnTensorSpec* tensor = spec.add_tensors();
  tensor->set_kind(kind);
  tensor->set_name(name);
  tensor->set_data_type(type);
  for (int64_t dim : dims) {
    tensor->add_dims(dim);
  }
  for (int64_t stride : PackedStrides(dims)) {
    tensor->add_strides(stride);
  }
  tensor->set_operand_index(operand_index);
  return spec.tensors_size() - 1;
}

struct ConvShape {
  int64_t n = 2, c = 3, k = 4, h = 6, w = 5, r = 3, s = 3;
  int64_t pad_lo = 1, pad_hi = 1, stride = 1;

  int64_t out_h() const { return (h + pad_lo + pad_hi - r) / stride + 1; }
  int64_t out_w() const { return (w + pad_lo + pad_hi - s) / stride + 1; }
  std::vector<int64_t> x_dims() const { return {n, c, h, w}; }
  std::vector<int64_t> w_dims() const { return {k, c, r, s}; }
  std::vector<int64_t> y_dims() const { return {n, k, out_h(), out_w()}; }
};

// Operands: 0 = x, 1 = w, [2 = bias,] last = y.
HipDnnGraphSpec ConvFpropSpec(const ConvShape& shape, bool bias_and_relu) {
  HipDnnGraphSpec spec;
  spec.set_name(bias_and_relu ? "conv_bias_relu" : "conv_fprop");
  spec.set_io_data_type(dnn::DataType::kFloat);
  const int x =
      AddTensor(spec, "x", HipDnnTensorSpec::OPERAND, shape.x_dims(), 0);
  const int w =
      AddTensor(spec, "w", HipDnnTensorSpec::OPERAND, shape.w_dims(), 1);
  int conv_result;
  if (bias_and_relu) {
    conv_result =
        AddTensor(spec, "conv", HipDnnTensorSpec::VIRTUAL, shape.y_dims());
  } else {
    conv_result =
        AddTensor(spec, "y", HipDnnTensorSpec::OPERAND, shape.y_dims(), 2);
  }
  HipDnnNodeSpec* node = spec.add_nodes();
  node->set_name("conv");
  HipDnnConvSpec* conv = node->mutable_conv();
  conv->set_kind(HipDnnConvSpec::FPROP);
  conv->set_lhs(x);
  conv->set_rhs(w);
  conv->set_result(conv_result);
  for (int i = 0; i < 2; ++i) {
    conv->add_pre_padding(shape.pad_lo);
    conv->add_post_padding(shape.pad_hi);
    conv->add_stride(shape.stride);
    conv->add_dilation(1);
  }
  if (!bias_and_relu) {
    return spec;
  }
  const int bias =
      AddTensor(spec, "bias", HipDnnTensorSpec::OPERAND, {1, shape.k, 1, 1}, 2);
  const int sum =
      AddTensor(spec, "sum", HipDnnTensorSpec::VIRTUAL, shape.y_dims());
  const int y =
      AddTensor(spec, "y", HipDnnTensorSpec::OPERAND, shape.y_dims(), 3);
  node = spec.add_nodes();
  node->set_name("bias_add");
  node->mutable_pointwise()->set_mode(HipDnnPointwiseSpec::ADD);
  node->mutable_pointwise()->set_in0(conv_result);
  node->mutable_pointwise()->set_in1(bias);
  node->mutable_pointwise()->set_result(sum);
  node->mutable_pointwise()->set_compute_type(dnn::DataType::kFloat);
  node = spec.add_nodes();
  node->set_name("relu");
  node->mutable_pointwise()->set_mode(HipDnnPointwiseSpec::RELU);
  node->mutable_pointwise()->set_in0(sum);
  node->mutable_pointwise()->set_result(y);
  node->mutable_pointwise()->set_compute_type(dnn::DataType::kFloat);
  return spec;
}

std::vector<float> Iota(int64_t size, float scale) {
  std::vector<float> values(size);
  for (int64_t i = 0; i < size; ++i) {
    values[i] = scale * static_cast<float>((i * 37) % 23 - 11);
  }
  return values;
}

std::vector<float> ReferenceConv(const ConvShape& shape,
                                 const std::vector<float>& x,
                                 const std::vector<float>& w,
                                 const std::vector<float>* bias) {
  std::vector<float> y(Volume(shape.y_dims()), 0.f);
  for (int64_t n = 0; n < shape.n; ++n) {
    for (int64_t k = 0; k < shape.k; ++k) {
      for (int64_t oh = 0; oh < shape.out_h(); ++oh) {
        for (int64_t ow = 0; ow < shape.out_w(); ++ow) {
          double sum = 0;
          for (int64_t c = 0; c < shape.c; ++c) {
            for (int64_t r = 0; r < shape.r; ++r) {
              for (int64_t s = 0; s < shape.s; ++s) {
                const int64_t ih = oh * shape.stride - shape.pad_lo + r;
                const int64_t iw = ow * shape.stride - shape.pad_lo + s;
                if (ih < 0 || ih >= shape.h || iw < 0 || iw >= shape.w) {
                  continue;
                }
                sum += x[((n * shape.c + c) * shape.h + ih) * shape.w + iw] *
                       w[((k * shape.c + c) * shape.r + r) * shape.s + s];
              }
            }
          }
          if (bias != nullptr) {
            sum = std::max(sum + (*bias)[k], 0.0);
          }
          y[((n * shape.k + k) * shape.out_h() + oh) * shape.out_w() + ow] =
              static_cast<float>(sum);
        }
      }
    }
  }
  return y;
}

class RocmHipDnnTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!IsHipDnnCompiledIn()) {
      GTEST_SKIP() << "XLA was built without hipDNN support.";
    }
    ASSERT_OK_AND_ASSIGN(platform_, PlatformManager::PlatformWithName("ROCM"));
    ASSERT_OK_AND_ASSIGN(executor_, platform_->ExecutorForDevice(0));
    ASSERT_OK_AND_ASSIGN(stream_, executor_->CreateStream());
    ASSERT_OK_AND_ASSIGN(hipdnn_, GetHipDnn(executor_));
    // The test target ships the hipDNN runtime it was built against, so a
    // backend that does not load is a failure, not a reason to skip.
    ASSERT_OK_AND_ASSIGN(const HipDnnInfo info, hipdnn_->Info());
    if (info.engine_plugins.empty()) {
      GTEST_SKIP() << "hipDNN " << info.backend_version
                   << " loaded no engine plugins, so it cannot run any graph.";
    }
  }

  DeviceAddressHandle Upload(const std::vector<float>& values) {
    DeviceAddress<float> memory =
        executor_->AllocateArray<float>(values.size());
    EXPECT_OK(
        stream_->Memcpy(&memory, values.data(), values.size() * sizeof(float)));
    return DeviceAddressHandle(executor_, memory);
  }

  DeviceAddressHandle Allocate(int64_t bytes) {
    return DeviceAddressHandle(executor_, executor_->Allocate(bytes));
  }

  std::vector<float> Download(const DeviceAddressBase& memory) {
    std::vector<float> values(memory.size() / sizeof(float));
    EXPECT_OK(stream_->Memcpy(values.data(), memory, memory.size()));
    EXPECT_OK(stream_->BlockHostUntilDone());
    return values;
  }

  // Compiles, loads and executes `spec` twice. `inputs` are the leading
  // operands; the single output of `output_size` floats is returned.
  absl::StatusOr<std::vector<float>> CompileAndRun(
      const HipDnnGraphSpec& spec, const HipDnnPlanRequest& request,
      const std::vector<std::vector<float>>& inputs, int64_t output_size,
      HipDnnCompiledGraph* compiled_out = nullptr) {
    absl::StatusOr<std::string> serialized = hipdnn_->Compile(spec, request);
    if (!serialized.ok()) {
      return serialized.status();
    }
    absl::StatusOr<HipDnnCompiledGraph> compiled =
        ParseHipDnnCompiledGraph(*serialized);
    if (!compiled.ok()) {
      return compiled.status();
    }
    if (compiled_out != nullptr) {
      *compiled_out = *compiled;
    }
    absl::StatusOr<std::unique_ptr<dnn::DnnGraph>> graph =
        hipdnn_->Load(*stream_, *serialized);
    if (!graph.ok()) {
      return graph.status();
    }

    std::vector<DeviceAddressHandle> buffers;
    std::vector<DeviceAddressBase> operands;
    for (const std::vector<float>& input : inputs) {
      buffers.push_back(Upload(input));
      operands.push_back(buffers.back().address());
    }
    buffers.push_back(Allocate(output_size * sizeof(float)));
    const DeviceAddressBase output = buffers.back().address();
    operands.push_back(output);
    if (compiled->workspace_size() > 0) {
      buffers.push_back(Allocate(compiled->workspace_size()));
      operands.push_back(buffers.back().address());
    }
    for (int i = 0; i < 2; ++i) {
      absl::Status status =
          (*graph)->Execute(*stream_, absl::MakeSpan(operands),
                            /*local_device_ordinal=*/0);
      if (!status.ok()) {
        return status;
      }
    }
    return Download(output);
  }

  Platform* platform_ = nullptr;
  StreamExecutor* executor_ = nullptr;
  std::unique_ptr<Stream> stream_;
  HipDnn* hipdnn_ = nullptr;
};

void ExpectNear(const std::vector<float>& expected,
                const std::vector<float>& actual, float tolerance) {
  ASSERT_EQ(expected.size(), actual.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    ASSERT_NEAR(expected[i], actual[i],
                tolerance * std::max(1.f, std::fabs(expected[i])))
        << "at " << i;
  }
}

TEST_F(RocmHipDnnTest, InfoNamesTheStack) {
  ASSERT_OK_AND_ASSIGN(const HipDnnInfo info, hipdnn_->Info());
  EXPECT_THAT(info.frontend_version, Not(IsEmpty()));
  EXPECT_THAT(info.backend_version, Not(IsEmpty()));
  EXPECT_THAT(info.Identity(), HasSubstr(info.backend_version));
}

TEST_F(RocmHipDnnTest, ConvolutionMatchesReferenceAndIsCounted) {
  const ConvShape shape;
  const HipDnnGraphSpec spec = ConvFpropSpec(shape, /*bias_and_relu=*/false);
  const std::vector<float> x = Iota(Volume(shape.x_dims()), 0.25f);
  const std::vector<float> w = Iota(Volume(shape.w_dims()), 0.125f);

  ASSERT_OK_AND_ASSIGN(const HipDnnPlanInfo plan, hipdnn_->Probe(spec, {}));
  EXPECT_THAT(plan.engine_name, HasSubstr("MIOPEN_ENGINE"));

  const HipDnnStats before = hipdnn_->stats();
  HipDnnCompiledGraph compiled;
  ASSERT_OK_AND_ASSIGN(
      const std::vector<float> y,
      CompileAndRun(spec, {}, {x, w}, Volume(shape.y_dims()), &compiled));
  ExpectNear(ReferenceConv(shape, x, w, nullptr), y, 1e-4f);
  EXPECT_EQ(compiled.engine_id(), plan.engine_id);

  const HipDnnStats after = hipdnn_->stats();
  EXPECT_EQ(after.graphs_loaded, before.graphs_loaded + 1);
  EXPECT_EQ(after.executions, before.executions + 2);
  EXPECT_GT(after.plans_built, before.plans_built);
}

TEST_F(RocmHipDnnTest, FusedConvolutionBiasReluMatchesReference) {
  const ConvShape shape;
  const HipDnnGraphSpec spec = ConvFpropSpec(shape, /*bias_and_relu=*/true);
  const std::vector<float> x = Iota(Volume(shape.x_dims()), 0.25f);
  const std::vector<float> w = Iota(Volume(shape.w_dims()), 0.125f);
  const std::vector<float> bias = Iota(shape.k, 0.5f);
  ASSERT_OK_AND_ASSIGN(
      const std::vector<float> y,
      CompileAndRun(spec, {}, {x, w, bias}, Volume(shape.y_dims())));
  ExpectNear(ReferenceConv(shape, x, w, &bias), y, 1e-4f);
}

TEST_F(RocmHipDnnTest, DeterminismSelectsTheDeterministicEngine) {
  const ConvShape shape;
  const HipDnnGraphSpec spec = ConvFpropSpec(shape, /*bias_and_relu=*/false);
  HipDnnPlanRequest request;
  request.require_determinism = true;
  ASSERT_OK_AND_ASSIGN(const HipDnnPlanInfo plan,
                       hipdnn_->Probe(spec, request));
  EXPECT_EQ(plan.engine_name, "MIOPEN_ENGINE_DETERMINISTIC");

  // The default engine is not deterministic, so pinning it must fail.
  ASSERT_OK_AND_ASSIGN(const HipDnnPlanInfo default_plan,
                       hipdnn_->Probe(spec, {}));
  ASSERT_NE(default_plan.engine_id, plan.engine_id);
  request.engine_id = default_plan.engine_id;
  EXPECT_THAT(
      hipdnn_->Probe(spec, request),
      StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("deterministic")));

  const std::vector<float> x = Iota(Volume(shape.x_dims()), 0.25f);
  const std::vector<float> w = Iota(Volume(shape.w_dims()), 0.125f);
  request.engine_id = plan.engine_id;
  HipDnnCompiledGraph compiled;
  ASSERT_OK_AND_ASSIGN(
      const std::vector<float> first,
      CompileAndRun(spec, request, {x, w}, Volume(shape.y_dims()), &compiled));
  EXPECT_TRUE(compiled.require_determinism());
  ASSERT_OK_AND_ASSIGN(
      const std::vector<float> second,
      CompileAndRun(spec, request, {x, w}, Volume(shape.y_dims())));
  EXPECT_EQ(0, std::memcmp(first.data(), second.data(),
                           first.size() * sizeof(float)));
}

TEST_F(RocmHipDnnTest, UnsupportedGraphsAreUnimplemented) {
  ConvShape shape;
  shape.pad_lo = 0;
  shape.pad_hi = 1;
  const HipDnnGraphSpec spec = ConvFpropSpec(shape, /*bias_and_relu=*/false);
  EXPECT_THAT(hipdnn_->Probe(spec, {}),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("no engine accepts the graph")));
  EXPECT_THAT(hipdnn_->Compile(spec, {}),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST_F(RocmHipDnnTest, MalformedSpecsAreRejected) {
  const ConvShape shape;
  HipDnnGraphSpec spec = ConvFpropSpec(shape, /*bias_and_relu=*/false);
  spec.mutable_nodes(0)->mutable_conv()->set_rhs(17);
  EXPECT_THAT(hipdnn_->Probe(spec, {}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not exist")));

  spec = ConvFpropSpec(shape, /*bias_and_relu=*/false);
  spec.mutable_tensors(2)->set_operand_index(5);
  EXPECT_THAT(hipdnn_->Probe(spec, {}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not bind operand 2")));

  EXPECT_THAT(hipdnn_->Load(*stream_, "not a compiled graph"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(RocmHipDnnTest, LoadRejectsEnginesThatAreGone) {
  const ConvShape shape;
  const HipDnnGraphSpec spec = ConvFpropSpec(shape, /*bias_and_relu=*/false);
  ASSERT_OK_AND_ASSIGN(const std::string serialized,
                       hipdnn_->Compile(spec, {}));
  ASSERT_OK_AND_ASSIGN(HipDnnCompiledGraph compiled,
                       ParseHipDnnCompiledGraph(serialized));
  compiled.set_engine_id(compiled.engine_id() + 12345);
  absl::StatusOr<std::unique_ptr<dnn::DnnGraph>> graph =
      hipdnn_->Load(*stream_, compiled.SerializeAsString());
  ASSERT_FALSE(graph.ok());
  EXPECT_THAT(graph.status().message(), HasSubstr("hipDNN"));
}

TEST_F(RocmHipDnnTest, ExecuteChecksOperandsAndWorkspace) {
  const ConvShape shape;
  const HipDnnGraphSpec spec = ConvFpropSpec(shape, /*bias_and_relu=*/false);
  ASSERT_OK_AND_ASSIGN(const std::string serialized,
                       hipdnn_->Compile(spec, {}));
  ASSERT_OK_AND_ASSIGN(const HipDnnCompiledGraph compiled,
                       ParseHipDnnCompiledGraph(serialized));
  ASSERT_OK_AND_ASSIGN(const std::unique_ptr<dnn::DnnGraph> graph,
                       hipdnn_->Load(*stream_, serialized));

  DeviceAddressHandle x = Upload(Iota(Volume(shape.x_dims()), 0.25f));
  DeviceAddressHandle w = Upload(Iota(Volume(shape.w_dims()), 0.125f));
  DeviceAddressHandle y = Allocate(Volume(shape.y_dims()) * sizeof(float));

  std::vector<DeviceAddressBase> too_few = {x.address(), w.address()};
  EXPECT_THAT(graph->Execute(*stream_, absl::MakeSpan(too_few), 0),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("binds 3 operands")));

  if (compiled.workspace_size() > 0) {
    std::vector<DeviceAddressBase> no_workspace = {x.address(), w.address(),
                                                   y.address()};
    EXPECT_THAT(graph->Execute(*stream_, absl::MakeSpan(no_workspace), 0),
                StatusIs(absl::StatusCode::kInternal,
                         HasSubstr("bytes were allocated")));
  }
}

// Layer norm in the form XLA's norm rewriter produces. Operands: 0 = x,
// 1 = scale, 2 = y, 3 = bias.
TEST_F(RocmHipDnnTest, LayerNormRunnerMatchesReference) {
  const int64_t rows = 5, features = 12;
  HipDnnGraphSpec spec;
  spec.set_name("layer_norm");
  spec.set_io_data_type(dnn::DataType::kFloat);
  const int x = AddTensor(spec, "x", HipDnnTensorSpec::OPERAND,
                          {rows, features, 1, 1}, 0);
  const int scale = AddTensor(spec, "scale", HipDnnTensorSpec::OPERAND,
                              {1, features, 1, 1}, 1);
  const int y = AddTensor(spec, "y", HipDnnTensorSpec::OPERAND,
                          {rows, features, 1, 1}, 2);
  const int bias = AddTensor(spec, "bias", HipDnnTensorSpec::OPERAND,
                             {1, features, 1, 1}, 3);
  const int epsilon =
      AddTensor(spec, "epsilon", HipDnnTensorSpec::HOST_SCALAR, {1, 1, 1, 1});
  spec.mutable_tensors(epsilon)->set_host_scalar(
      HipDnnTensorSpec::CONSTANT_F32);
  spec.mutable_tensors(epsilon)->set_constant_f32(1e-3f);
  HipDnnNodeSpec* node = spec.add_nodes();
  node->set_name("layer_norm");
  HipDnnLayerNormSpec* norm = node->mutable_layer_norm();
  norm->set_kind(HipDnnLayerNormSpec::FWD_INFER);
  norm->set_x(x);
  norm->set_scale(scale);
  norm->set_bias(bias);
  norm->set_epsilon(epsilon);
  norm->set_result(y);
  norm->set_normalized_dim_count(3);

  ASSERT_OK_AND_ASSIGN(const HipDnnPlanInfo plan, hipdnn_->Probe(spec, {}));
  ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<const dnn::NormRunner> runner,
      hipdnn_->NormRunner(spec, plan.engine_id, plan.workspace_size));
  EXPECT_EQ(runner->GetWorkspaceSize(), plan.workspace_size);

  const std::vector<float> x_values = Iota(rows * features, 0.3f);
  const std::vector<float> scale_values = Iota(features, 0.1f);
  const std::vector<float> bias_values = Iota(features, 0.05f);
  DeviceAddressHandle x_buffer = Upload(x_values);
  DeviceAddressHandle scale_buffer = Upload(scale_values);
  DeviceAddressHandle y_buffer = Allocate(rows * features * sizeof(float));
  DeviceAddressHandle bias_buffer = Upload(bias_values);
  DeviceAddressHandle scratch =
      Allocate(std::max<int64_t>(plan.workspace_size, 1));
  ASSERT_OK((*runner)(stream_.get(), /*profile_result=*/nullptr,
                      scratch.address(),
                      {x_buffer.address(), scale_buffer.address(),
                       y_buffer.address(), bias_buffer.address()}));

  std::vector<float> expected(rows * features);
  for (int64_t r = 0; r < rows; ++r) {
    double mean = 0, variance = 0;
    for (int64_t i = 0; i < features; ++i) {
      mean += x_values[r * features + i];
    }
    mean /= features;
    for (int64_t i = 0; i < features; ++i) {
      const double d = x_values[r * features + i] - mean;
      variance += d * d;
    }
    variance /= features;
    for (int64_t i = 0; i < features; ++i) {
      expected[r * features + i] = static_cast<float>(
          scale_values[i] * (x_values[r * features + i] - mean) /
              std::sqrt(variance + 1e-3) +
          bias_values[i]);
    }
  }
  ExpectNear(expected, Download(y_buffer.address()), 1e-4f);
}

}  // namespace
}  // namespace stream_executor::gpu
