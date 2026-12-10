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

#include "xla/stream_executor/rocm/hip_dnn.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "absl/types/span.h"
#include "third_party/cudnn_frontend/include/cudnn_frontend.h"
#include "xla/stream_executor/activate_context.h"
#include "xla/stream_executor/cuda/cudnn_frontend_helpers.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_address_handle.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/engine_options.h"
#include "xla/stream_executor/gpu/cudnn_graph.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/rocm/hip_dnn_graph.pb.h"
#include "xla/stream_executor/rocm/hipdnn_api_wrappers.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"

namespace stream_executor::gpu {
namespace {

// hipDNN is used through the cuDNN frontend API, as the compiler uses it.
namespace fe = cudnn_frontend;

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::FloatEq;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::Pointwise;

// The plans that hipDNN offers for a convolution, in their order. A plan has
// the name of its engine.
constexpr char kMIOpenEngine[] = "MIOPEN_ENGINE";
constexpr char kMIOpenDeterministicEngine[] = "MIOPEN_ENGINE_DETERMINISTIC";

// MIOpen keeps what it finds out about a convolution in a find database in
// the home directory, and the workspace that hipDNN reports for a plan
// depends on whether the convolution is in there. Point MIOpen at a database
// of this test's own, which starts empty, so that the workspace sizes do not
// depend on earlier runs.
class MIOpenFindDbEnvironment : public ::testing::Environment {
 public:
  void SetUp() override {
    std::string directory =
        absl::StrCat(::testing::TempDir(), "/miopen_user_db_XXXXXX");
    ASSERT_NE(mkdtemp(directory.data()), nullptr);
    ASSERT_EQ(setenv("MIOPEN_USER_DB_PATH", directory.c_str(), 1), 0);
  }
};

const ::testing::Environment* const kMIOpenFindDbEnvironment =
    ::testing::AddGlobalTestEnvironment(new MIOpenFindDbEnvironment);

// The convolution that the tests run: cross-correlation of a
// [batch, 4, 7, 10] input with a [6, 4, 3, 3] filter, padding 1, stride 1,
// f32, NCHW, to which a bias and an activation can be added. hipDNN fuses a
// convolution with an optional bias and a ReLU, which can have clips.
//
// The graphs are described through the cuDNN frontend API, as the compiler
// describes them. The test fixture loads hipDNN before the first of them is.
constexpr int64_t kInputFeatures = 4;
constexpr int64_t kOutputFeatures = 6;
constexpr int64_t kHeight = 7;
constexpr int64_t kWidth = 10;
constexpr int64_t kKernelSize = 3;
constexpr int64_t kPadding = 1;

struct ConvSpec {
  int64_t batch = 2;
  bool bias = false;
  bool relu = false;
  // Clips of the ReLU: the activation is then clamp(x, lower, upper).
  std::optional<float> lower_clip;
  std::optional<float> upper_clip;
};

int64_t InputCount(const ConvSpec& spec) { return spec.bias ? 3 : 2; }

// Builds the hipDNN graph of the convolution, the way the compiler builds
// graphs: the tensors are the operands followed by the results, with the UIDs
// in that order.
fe::graph::Graph ConvolutionGraph(const ConvSpec& spec) {
  const fe::DataType_t type = fe::DataType_t::FLOAT;
  auto tensor = [&](std::vector<int64_t> dims, std::vector<int64_t> strides,
                    int64_t operand) {
    return fe::graph::Tensor_attributes()
        .set_dim(dims)
        .set_stride(strides)
        .set_data_type(type)
        .set_uid(CuDnnTensorUID(operand));
  };
  const std::vector<int64_t> output_dims = {spec.batch, kOutputFeatures,
                                            kHeight, kWidth};

  fe::graph::Graph graph;
  graph.set_intermediate_data_type(type);
  auto input = graph.tensor(tensor(
      {spec.batch, kInputFeatures, kHeight, kWidth},
      {kInputFeatures * kHeight * kWidth, kHeight * kWidth, kWidth, 1}, 0));
  auto filter = graph.tensor(
      tensor({kOutputFeatures, kInputFeatures, kKernelSize, kKernelSize},
             {kInputFeatures * kKernelSize * kKernelSize,
              kKernelSize * kKernelSize, kKernelSize, 1},
             1));
  auto result = graph.conv_fprop(
      input, filter,
      fe::graph::Conv_fprop_attributes()
          .set_pre_padding({kPadding, kPadding})
          .set_post_padding({kPadding, kPadding})
          .set_stride({1, 1})
          .set_dilation({1, 1})
          .set_convolution_mode(fe::ConvolutionMode_t::CROSS_CORRELATION)
          .set_compute_data_type(type));
  result->set_dim(output_dims).set_data_type(type);
  if (spec.bias) {
    auto bias = graph.tensor(
        tensor({1, kOutputFeatures, 1, 1}, {kOutputFeatures, 1, 1, 1}, 2));
    result = graph.pointwise(result, bias,
                             fe::graph::Pointwise_attributes()
                                 .set_mode(fe::PointwiseMode_t::ADD)
                                 .set_compute_data_type(type));
    result->set_data_type(type);
  }
  if (spec.relu) {
    fe::graph::Pointwise_attributes relu;
    relu.set_mode(fe::PointwiseMode_t::RELU_FWD).set_compute_data_type(type);
    if (spec.lower_clip.has_value()) {
      relu.set_relu_lower_clip(*spec.lower_clip);
    }
    if (spec.upper_clip.has_value()) {
      relu.set_relu_upper_clip(*spec.upper_clip);
    }
    result = graph.pointwise(result, relu);
    result->set_data_type(type);
  }
  result->set_output(true)
      .set_dim(output_dims)
      .set_stride(
          {kOutputFeatures * kHeight * kWidth, kHeight * kWidth, kWidth, 1})
      .set_uid(CuDnnTensorUID(InputCount(spec)));
  return graph;
}

// The host side of the convolution: its operands, and the result that a
// straightforward implementation computes from them.
struct Convolution {
  std::vector<float> input;
  std::vector<float> filter;
  std::vector<float> bias;
  std::vector<float> expected;
};

// The operands are multiples of 1/8 in [-2, 2]. Every product and every sum
// of the convolution is then exact in f32, whatever the order of the
// summation, so the result does not depend on the algorithm.
Convolution MakeConvolution(const ConvSpec& spec) {
  uint32_t state = 1;
  auto next = [&state] {
    state = state * 1664525 + 1013904223;
    return (static_cast<int>(state >> 16) % 33 - 16) / 8.0f;
  };
  Convolution conv;
  conv.input.resize(spec.batch * kInputFeatures * kHeight * kWidth);
  conv.filter.resize(kOutputFeatures * kInputFeatures * kKernelSize *
                     kKernelSize);
  conv.bias.resize(kOutputFeatures);
  std::generate(conv.input.begin(), conv.input.end(), next);
  std::generate(conv.filter.begin(), conv.filter.end(), next);
  std::generate(conv.bias.begin(), conv.bias.end(), next);

  conv.expected.resize(spec.batch * kOutputFeatures * kHeight * kWidth);
  for (int64_t n = 0; n < spec.batch; ++n) {
    for (int64_t k = 0; k < kOutputFeatures; ++k) {
      for (int64_t y = 0; y < kHeight; ++y) {
        for (int64_t x = 0; x < kWidth; ++x) {
          float sum = 0;
          for (int64_t c = 0; c < kInputFeatures; ++c) {
            for (int64_t i = 0; i < kKernelSize; ++i) {
              for (int64_t j = 0; j < kKernelSize; ++j) {
                const int64_t in_y = y + i - kPadding;
                const int64_t in_x = x + j - kPadding;
                if (in_y < 0 || in_y >= kHeight || in_x < 0 || in_x >= kWidth) {
                  continue;
                }
                sum +=
                    conv.input[((n * kInputFeatures + c) * kHeight + in_y) *
                                   kWidth +
                               in_x] *
                    conv.filter[((k * kInputFeatures + c) * kKernelSize + i) *
                                    kKernelSize +
                                j];
              }
            }
          }
          if (spec.bias) {
            sum += conv.bias[k];
          }
          if (spec.relu) {
            sum = std::max(sum, spec.lower_clip.value_or(0.0f));
            if (spec.upper_clip.has_value()) {
              sum = std::min(sum, *spec.upper_clip);
            }
          }
          conv.expected[((n * kOutputFeatures + k) * kHeight + y) * kWidth +
                        x] = sum;
        }
      }
    }
  }
  return conv;
}

class HipDnnTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_OK_AND_ASSIGN(Platform * platform,
                         PlatformManager::PlatformWithName("ROCM"));
    ASSERT_OK_AND_ASSIGN(executor_, platform->ExecutorForDevice(0));
    ASSERT_OK_AND_ASSIGN(stream_, executor_->CreateStream());
    dnn_ = executor_->AsDnn();
    ASSERT_NE(dnn_, nullptr);
    // Has to come before the first use of the hipDNN frontend.
    ASSERT_OK(CheckHipDnnAvailable(dnn_));
  }

  // Prepares the graph of the convolution and builds the plan `plan_id` of
  // it, or the plan that hipDNN chooses if there is no `plan_id`.
  absl::StatusOr<CudnnGraph> Compile(const ConvSpec& spec,
                                     std::optional<int64_t> plan_id,
                                     const EngineOptions& options = {}) {
    CudnnGraph graph(ConvolutionGraph(spec));
    ABSL_RETURN_IF_ERROR(
        graph.Prepare(dnn_, executor_->GetDeviceDescription(), options));
    ABSL_RETURN_IF_ERROR(
        graph.Build(dnn_, executor_->GetDeviceDescription(), plan_id));
    return graph;
  }

  // Returns `graph` serialized, as the compiler stores it for the runtime.
  absl::StatusOr<HipDnnGraphProto> Serialize(const CudnnGraph& graph) {
    ABSL_ASSIGN_OR_RETURN(std::string serialized, graph.Serialize());
    HipDnnGraphProto proto;
    if (!proto.ParseFromString(serialized)) {
      return absl::InternalError("Serialize() did not write a proto");
    }
    return proto;
  }

  absl::StatusOr<HipDnnGraphProto> CompileAndSerialize(
      const ConvSpec& spec, std::optional<int64_t> plan_id) {
    ABSL_ASSIGN_OR_RETURN(CudnnGraph graph, Compile(spec, plan_id));
    return Serialize(graph);
  }

  absl::StatusOr<std::unique_ptr<dnn::DnnGraph>> Deserialize(
      const HipDnnGraphProto& proto) {
    return dnn_->DeserializeGraph(*stream_, proto.SerializeAsString(),
                                  /*target_device=*/std::nullopt);
  }

  // Runs `graph` on `stream` with the operands of the convolution, giving it a
  // workspace of `workspace_size` bytes, and returns the result.
  absl::StatusOr<std::vector<float>> Run(const dnn::DnnGraph& graph,
                                         const ConvSpec& spec,
                                         const Convolution& conv,
                                         int64_t workspace_size,
                                         Stream& stream) {
    // The operands are on the device of the stream.
    StreamExecutor* executor = stream.parent();
    std::vector<DeviceAddressHandle> buffers;
    std::vector<DeviceAddressBase> operands;
    auto add_operand = [&](size_t size) {
      buffers.emplace_back(executor, executor->Allocate(size));
      operands.push_back(buffers.back().address());
    };
    auto upload = [&](const std::vector<float>& values) -> absl::Status {
      add_operand(values.size() * sizeof(float));
      return stream.Memcpy(&operands.back(), values.data(),
                           values.size() * sizeof(float));
    };
    ABSL_RETURN_IF_ERROR(upload(conv.input));
    ABSL_RETURN_IF_ERROR(upload(conv.filter));
    if (spec.bias) {
      ABSL_RETURN_IF_ERROR(upload(conv.bias));
    }
    // The result has to come from this execution: memory that is allocated
    // anew can still hold the result of an earlier one. Start from a value
    // that no element of a result has.
    const std::vector<float> stale(conv.expected.size(), 1e6f);
    ABSL_RETURN_IF_ERROR(upload(stale));
    const DeviceAddressBase output = operands.back();
    if (workspace_size > 0) {
      add_operand(workspace_size);
    }

    ABSL_RETURN_IF_ERROR(graph.Execute(stream, absl::MakeSpan(operands),
                                       /*local_device_ordinal=*/0));
    std::vector<float> result(conv.expected.size());
    ABSL_RETURN_IF_ERROR(
        stream.Memcpy(result.data(), output, result.size() * sizeof(float)));
    ABSL_RETURN_IF_ERROR(stream.BlockHostUntilDone());
    return result;
  }

  absl::StatusOr<std::vector<float>> Run(const dnn::DnnGraph& graph,
                                         const ConvSpec& spec,
                                         const Convolution& conv,
                                         int64_t workspace_size) {
    return Run(graph, spec, conv, workspace_size, *stream_);
  }

  StreamExecutor* executor_ = nullptr;
  std::unique_ptr<Stream> stream_;
  dnn::DnnSupport* dnn_ = nullptr;
};

// The name and the workspace size of the plan of a deserialized graph: of the
// plan that was built for it, not of the one that it was compiled with.
struct Plan {
  std::string name;
  int64_t workspace_size = -1;
};

absl::StatusOr<Plan> PlanOf(const dnn::DnnGraph& graph) {
  const fe::graph::Graph& hipdnn_graph =
      static_cast<const CudnnGraph&>(graph).Graph();
  Plan plan;
  if (hipdnn_graph.get_plan_name(plan.name).is_bad() ||
      hipdnn_graph.get_workspace_size(plan.workspace_size).is_bad()) {
    return absl::InternalError("The graph has no execution plan");
  }
  return plan;
}

TEST_F(HipDnnTest, ReportsTheVersionOfTheBackendLibrary) {
  ASSERT_OK_AND_ASSIGN(const std::string version,
                       rocm::GetLoadedHipDnnVersionString());
  // It is a version of its own, and not that of the frontend, which is what
  // TF_HIPDNN_VERSION is.
  EXPECT_THAT(version, ::testing::MatchesRegex("[0-9]+\\.[0-9]+\\.[0-9]+.*"));
  ASSERT_OK_AND_ASSIGN(const SemanticVersion semantic_version,
                       rocm::GetLoadedHipDnnVersion());
  EXPECT_TRUE(semantic_version.IsValid());
  EXPECT_EQ(semantic_version.major_version(),
            rocm::GetHipDnnFrontendVersion().major_version());
}

TEST_F(HipDnnTest, OffersBothMIOpenEnginesForAConvolution) {
  CudnnGraph graph(ConvolutionGraph({}));
  ASSERT_OK(graph.Prepare(dnn_, executor_->GetDeviceDescription(), {}));
  EXPECT_EQ(graph.Graph().get_execution_plan_count(), 2);

  ASSERT_OK(graph.Build(dnn_, executor_->GetDeviceDescription(), 0));
  ASSERT_OK_AND_ASSIGN(HipDnnGraphProto proto, Serialize(graph));
  EXPECT_EQ(proto.plan_name(), kMIOpenEngine);
  EXPECT_EQ(graph.WorkspaceSize(), proto.workspace_size());

  ASSERT_OK(graph.Build(dnn_, executor_->GetDeviceDescription(), 1));
  ASSERT_OK_AND_ASSIGN(proto, Serialize(graph));
  EXPECT_EQ(proto.plan_name(), kMIOpenDeterministicEngine);
}

TEST_F(HipDnnTest, BuildsThePlanThatHipDnnRanksFirstWithoutAPlanId) {
  ASSERT_OK_AND_ASSIGN(const HipDnnGraphProto proto,
                       CompileAndSerialize({}, std::nullopt));
  EXPECT_EQ(proto.plan_name(), kMIOpenEngine);
}

TEST_F(HipDnnTest, RunsAConvolutionAfterARoundTrip) {
  const ConvSpec spec;
  const Convolution conv = MakeConvolution(spec);
  for (const int64_t plan_id : {0, 1}) {
    SCOPED_TRACE(absl::StrCat("plan ", plan_id));
    ASSERT_OK_AND_ASSIGN(HipDnnGraphProto proto,
                         CompileAndSerialize(spec, plan_id));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<dnn::DnnGraph> graph,
                         Deserialize(proto));

    // The plan is built again on the engine that the graph was compiled on,
    // which for plan 1 is not the one that hipDNN ranks first, and fits the
    // workspace that was recorded.
    ASSERT_OK_AND_ASSIGN(const Plan plan, PlanOf(*graph));
    EXPECT_EQ(plan.name,
              plan_id == 0 ? kMIOpenEngine : kMIOpenDeterministicEngine);
    EXPECT_LE(plan.workspace_size, proto.workspace_size());

    EXPECT_THAT(Run(*graph, spec, conv, proto.workspace_size()),
                IsOkAndHolds(Pointwise(FloatEq(), conv.expected)));
    // A second execution takes the path of a plan that is tied to its handle.
    EXPECT_THAT(Run(*graph, spec, conv, proto.workspace_size()),
                IsOkAndHolds(Pointwise(FloatEq(), conv.expected)));
  }
}

TEST_F(HipDnnTest, RunsACompiledConvolutionWithoutARoundTrip) {
  const ConvSpec spec;
  const Convolution conv = MakeConvolution(spec);
  ASSERT_OK_AND_ASSIGN(CudnnGraph graph, Compile(spec, 0));
  const int64_t workspace_size = graph.WorkspaceSize();
  EXPECT_THAT(Run(graph, spec, conv, workspace_size),
              IsOkAndHolds(Pointwise(FloatEq(), conv.expected)));
}

TEST_F(HipDnnTest, RunsFusedConvolutionsAfterARoundTrip) {
  struct Case {
    std::string name;
    ConvSpec spec;
  };
  const std::vector<Case> cases = {
      {"relu", {.relu = true}},
      {"bias and relu", {.bias = true, .relu = true}},
      {"bias and clamp",
       {.bias = true, .relu = true, .lower_clip = 0.0f, .upper_clip = 6.0f}},
      {"clamp", {.relu = true, .lower_clip = -0.5f, .upper_clip = 1.25f}},
  };
  for (const Case& test_case : cases) {
    SCOPED_TRACE(test_case.name);
    const Convolution conv = MakeConvolution(test_case.spec);
    ASSERT_OK_AND_ASSIGN(HipDnnGraphProto proto,
                         CompileAndSerialize(test_case.spec, 0));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<dnn::DnnGraph> graph,
                         Deserialize(proto));
    ASSERT_OK_AND_ASSIGN(const Plan plan, PlanOf(*graph));
    EXPECT_EQ(plan.name, proto.plan_name());
    EXPECT_LE(plan.workspace_size, proto.workspace_size());
    EXPECT_THAT(Run(*graph, test_case.spec, conv, proto.workspace_size()),
                IsOkAndHolds(Pointwise(FloatEq(), conv.expected)));
  }
}

// A graph is on the handles of the device that its plan was built on. The
// runtime deserializes a graph for each device that runs an executable, and a
// graph that is run on another device than its own says so.
TEST_F(HipDnnTest, ExecutesAGraphOnItsDeviceAlone) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("ROCM"));
  if (platform->VisibleDeviceCount() < 2) {
    GTEST_SKIP() << "Needs two devices.";
  }
  ASSERT_OK_AND_ASSIGN(StreamExecutor * other_executor,
                       platform->ExecutorForDevice(1));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Stream> other_stream,
                       other_executor->CreateStream());
  dnn::DnnSupport* other_dnn = other_executor->AsDnn();
  ASSERT_NE(other_dnn, nullptr);

  const ConvSpec spec;
  const Convolution conv = MakeConvolution(spec);
  ASSERT_OK_AND_ASSIGN(HipDnnGraphProto proto, CompileAndSerialize(spec, 0));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<dnn::DnnGraph> graph,
                       Deserialize(proto));
  EXPECT_THAT(
      Run(*graph, spec, conv, proto.workspace_size(), *other_stream),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               AllOf(HasSubstr("device 0"), HasSubstr("not on device 1"))));

  // The other device runs the graph that is deserialized for it, from what
  // was compiled on the first device.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<dnn::DnnGraph> other_graph,
      other_dnn->DeserializeGraph(*other_stream, proto.SerializeAsString(),
                                  /*target_device=*/std::nullopt));
  for (int i = 0; i < 2; ++i) {
    EXPECT_THAT(
        Run(*other_graph, spec, conv, proto.workspace_size(), *other_stream),
        IsOkAndHolds(Pointwise(FloatEq(), conv.expected)));
    EXPECT_THAT(Run(*graph, spec, conv, proto.workspace_size()),
                IsOkAndHolds(Pointwise(FloatEq(), conv.expected)));
  }
}

TEST_F(HipDnnTest, FollowsTheStreamOfAnExecution) {
  const ConvSpec spec;
  const Convolution conv = MakeConvolution(spec);
  ASSERT_OK_AND_ASSIGN(HipDnnGraphProto proto, CompileAndSerialize(spec, 0));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<dnn::DnnGraph> graph,
                       Deserialize(proto));

  // The one execution handle of the device is bound to another stream for
  // each of these, also to one that takes the place of a destroyed stream.
  EXPECT_THAT(Run(*graph, spec, conv, proto.workspace_size()),
              IsOkAndHolds(Pointwise(FloatEq(), conv.expected)));
  for (int i = 0; i < 3; ++i) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<Stream> other_stream,
                         executor_->CreateStream());
    EXPECT_THAT(Run(*graph, spec, conv, proto.workspace_size(), *other_stream),
                IsOkAndHolds(Pointwise(FloatEq(), conv.expected)));
  }
  EXPECT_THAT(Run(*graph, spec, conv, proto.workspace_size()),
              IsOkAndHolds(Pointwise(FloatEq(), conv.expected)));
}

TEST_F(HipDnnTest, BuildsOnlyTheDeterministicPlanIfDeterminismIsRequired) {
  const EngineOptions options(/*require_determinism=*/true,
                              /*allow_tf32=*/true,
                              /*require_command_buffer=*/false);
  // hipDNN keeps the plan of the engine that is not deterministic in its
  // list, and refuses to build it.
  EXPECT_THAT(
      Compile({}, 0, options).status(),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("build_plan_at_index"), HasSubstr("filtered"))));
  ASSERT_OK_AND_ASSIGN(CudnnGraph graph, Compile({}, 1, options));
  ASSERT_OK_AND_ASSIGN(HipDnnGraphProto proto, Serialize(graph));
  EXPECT_EQ(proto.plan_name(), kMIOpenDeterministicEngine);

  // Without a plan id, hipDNN builds the first plan that it does not refuse.
  ASSERT_OK_AND_ASSIGN(CudnnGraph first_graph,
                       Compile({}, std::nullopt, options));
  ASSERT_OK_AND_ASSIGN(proto, Serialize(first_graph));
  EXPECT_EQ(proto.plan_name(), kMIOpenDeterministicEngine);
}

TEST_F(HipDnnTest, RebuildsAPlainConvolutionWithinASmallerWorkspace) {
  // A convolution that MIOpen has not run, in any repetition of this test:
  // no other test has this batch size. MIOpen then asks for a workspace for
  // it, and settles for none once it has run the convolution.
  static int64_t batch = 3;
  const ConvSpec spec = {.batch = batch++};
  const Convolution conv = MakeConvolution(spec);
  ASSERT_OK_AND_ASSIGN(HipDnnGraphProto proto, CompileAndSerialize(spec, 0));
  ASSERT_GT(proto.workspace_size(), 0);

  // What a graph looks like that was compiled when MIOpen knew the
  // convolution, and is loaded when it does not: the plan that is built now
  // would ask for more workspace than was recorded. For a plain convolution
  // the engines can be told to plan within the recorded size.
  proto.set_workspace_size(0);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<dnn::DnnGraph> graph,
                       Deserialize(proto));
  ASSERT_OK_AND_ASSIGN(const Plan plan, PlanOf(*graph));
  EXPECT_EQ(plan.workspace_size, 0);
  EXPECT_THAT(Run(*graph, spec, conv, /*workspace_size=*/0),
              IsOkAndHolds(Pointwise(FloatEq(), conv.expected)));
}

TEST_F(HipDnnTest, RefusesAPlanThatNeedsMoreWorkspaceThanWasRecorded) {
  // A fused convolution with clips needs a workspace in NCHW, of a size that
  // does not vary, and the engines offer no way to limit it.
  const ConvSpec spec = {
      .bias = true, .relu = true, .lower_clip = 0.0f, .upper_clip = 6.0f};
  ASSERT_OK_AND_ASSIGN(HipDnnGraphProto proto, CompileAndSerialize(spec, 0));
  ASSERT_GT(proto.workspace_size(), 0);
  ASSERT_THAT(Deserialize(proto), IsOk());

  const int64_t workspace_size = proto.workspace_size();
  proto.set_workspace_size(workspace_size - 1);
  EXPECT_THAT(
      Deserialize(proto),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               AllOf(HasSubstr(absl::StrCat("needs a workspace of ",
                                            workspace_size, " bytes")),
                     HasSubstr(absl::StrCat(workspace_size - 1, " bytes")))));
  proto.set_workspace_size(0);
  EXPECT_THAT(Deserialize(proto),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST_F(HipDnnTest, BuildsAPlanWhoseRecordedWorkspaceTheEngineCannotPlanFor) {
  constexpr int64_t kWorkspaceSize = int64_t{1} << 40;

  // The engines refuse a workspace limit above the largest workspace that any
  // of their algorithms needs for the convolution.
  {
    ASSERT_OK_AND_ASSIGN(
        CudnnGraph prepared, [&]() -> absl::StatusOr<CudnnGraph> {
          CudnnGraph graph(ConvolutionGraph({}));
          ABSL_RETURN_IF_ERROR(
              graph.Prepare(dnn_, executor_->GetDeviceDescription(), {}));
          return graph;
        }());
    // A copy of the frontend graph shares the operation graph, and has a plan
    // list of its own.
    fe::graph::Graph graph = prepared.Graph();
    EXPECT_TRUE(graph
                    .create_execution_plan(
                        0, {{fe::KnobType_t::WORKSPACE, kWorkspaceSize}})
                    .is_bad());
  }

  // A plan that is built without the limit fits all the more.
  ASSERT_OK_AND_ASSIGN(HipDnnGraphProto proto, CompileAndSerialize({}, 0));
  proto.set_workspace_size(kWorkspaceSize);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<dnn::DnnGraph> graph,
                       Deserialize(proto));
  ASSERT_OK_AND_ASSIGN(const Plan plan, PlanOf(*graph));
  EXPECT_EQ(plan.name, proto.plan_name());
  EXPECT_LT(plan.workspace_size, proto.workspace_size());
}

TEST_F(HipDnnTest, RejectsMalformedSerializedGraphs) {
  ASSERT_OK_AND_ASSIGN(const HipDnnGraphProto valid,
                       CompileAndSerialize({}, 0));
  const std::string serialized = valid.SerializeAsString();
  ASSERT_THAT(Deserialize(valid), IsOk());
  auto deserialize = [&](const std::string& data) {
    return dnn_->DeserializeGraph(*stream_, data,
                                  /*target_device=*/std::nullopt);
  };

  // Not a HipDnnGraphProto at all.
  EXPECT_THAT(deserialize(""), StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(deserialize(std::string(64, 'Z')),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(deserialize(std::string(1024, '\0')),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // What hipDNN serialized, without the proto around it.
  EXPECT_THAT(deserialize(valid.graph()),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // Truncated, at every length.
  for (size_t size = 0; size < serialized.size(); ++size) {
    EXPECT_THAT(deserialize(serialized.substr(0, size)), Not(IsOk()))
        << "truncated to " << size << " of " << serialized.size() << " bytes";
  }

  // A HipDnnGraphProto with a field missing or out of range.
  HipDnnGraphProto proto = valid;
  proto.clear_graph();
  EXPECT_THAT(Deserialize(proto), StatusIs(absl::StatusCode::kInvalidArgument));
  proto = valid;
  proto.clear_plan_name();
  EXPECT_THAT(Deserialize(proto), StatusIs(absl::StatusCode::kInvalidArgument));
  proto = valid;
  proto.set_plan_name("");
  EXPECT_THAT(Deserialize(proto), StatusIs(absl::StatusCode::kInvalidArgument));
  // A version of the format that this build does not read.
  proto = valid;
  proto.set_format_version(valid.format_version() + 1);
  EXPECT_THAT(Deserialize(proto), StatusIs(absl::StatusCode::kInvalidArgument,
                                           HasSubstr("format has version")));
  proto = valid;
  proto.clear_format_version();
  EXPECT_THAT(Deserialize(proto), StatusIs(absl::StatusCode::kInvalidArgument));
  proto = valid;
  proto.clear_workspace_size();
  EXPECT_THAT(Deserialize(proto), StatusIs(absl::StatusCode::kInvalidArgument));
  proto = valid;
  proto.set_workspace_size(-1);
  EXPECT_THAT(Deserialize(proto), StatusIs(absl::StatusCode::kInvalidArgument));
  proto = valid;
  proto.clear_require_determinism();
  EXPECT_THAT(Deserialize(proto), StatusIs(absl::StatusCode::kInvalidArgument));

  // A graph that hipDNN cannot read: every failure names the call.
  proto = valid;
  proto.set_graph(std::string(64, 'Z'));
  EXPECT_THAT(Deserialize(proto),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("deserialize(")));
  proto = valid;
  proto.set_graph(valid.graph().substr(0, valid.graph().size() / 2));
  EXPECT_THAT(Deserialize(proto),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("deserialize(")));

  // A plan that hipDNN does not have for the graph.
  proto = valid;
  proto.set_plan_name("NO_SUCH_ENGINE");
  EXPECT_THAT(Deserialize(proto),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       AllOf(HasSubstr("no execution plan 'NO_SUCH_ENGINE'"),
                             HasSubstr(kMIOpenEngine))));
}

TEST_F(HipDnnTest, SaysHowToFindOutWhyAGraphIsDeclined) {
  // The MIOpen engines decline a convolution with a bias and no activation.
  CudnnGraph graph(ConvolutionGraph({.bias = true}));
  EXPECT_THAT(graph.Prepare(dnn_, executor_->GetDeviceDescription(), {}),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("No engine configurations available"),
                             HasSubstr("create_execution_plans("),
                             HasSubstr("HIPDNN_LOG_LEVEL=info"))));
}

TEST_F(HipDnnTest, NeedsADevice) {
  CudnnGraph graph(ConvolutionGraph({}));
  EXPECT_THAT(graph.Prepare(/*dnn_support=*/nullptr,
                            executor_->GetDeviceDescription(), {}),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("without a device")));
  EXPECT_THAT(graph.Build(/*dnn_support=*/nullptr,
                          executor_->GetDeviceDescription(), 0),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("without a device")));
  EXPECT_THAT(CheckHipDnnAvailable(/*dnn_support=*/nullptr),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("without a device")));
}

TEST_F(HipDnnTest, DoesNotSupportCommandBuffers) {
  CudnnGraph graph(ConvolutionGraph({}));
  EXPECT_THAT(
      graph.Prepare(dnn_, executor_->GetDeviceDescription(),
                    EngineOptions(/*require_determinism=*/false,
                                  /*allow_tf32=*/true,
                                  /*require_command_buffer=*/true)),
      StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("command buffers")));

  ASSERT_OK_AND_ASSIGN(CudnnGraph compiled, Compile({}, 0));
  EXPECT_THAT(compiled.SupportsExplicitCommandBufferConstruction(),
              IsOkAndHolds(false));
  std::vector<DeviceAddressBase> operands(3);
  EXPECT_THAT(
      compiled.PopulateOrUpdateRawCommandBuffer(
          *stream_, absl::MakeSpan(operands), /*hip_graph=*/nullptr,
          /*do_update=*/false),
      StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("command buffers")));
}

// The engines of hipDNN keep what they know about the plans of the graphs of
// a handle in state that is not synchronized: a plan is added to it when it is
// created, and taken from it when its graph is destroyed. XLA compiles the
// plans of a fusion, and several fusions, on the threads of the autotuner, and
// destroys a graph on whatever thread has it last. Every use of the
// compilation handle of a device therefore has to be serialized: creating,
// building and serializing the plans of a graph, deserializing a graph, and
// destroying one. Without that, a process that compiles convolutions crashes
// once in a while.
TEST_F(HipDnnTest, GraphsAreCompiledSerializedAndDestroyedOnSeveralThreads) {
  constexpr int kThreads = 8;
  constexpr int kGraphsPerThread = 48;
  const ConvSpec spec;
  ASSERT_OK_AND_ASSIGN(const HipDnnGraphProto proto,
                       CompileAndSerialize(spec, 0));

  absl::Mutex mutex;
  std::vector<absl::Status> failures;
  {
    tsl::thread::ThreadPool threads(tsl::Env::Default(), "hipdnn_graphs",
                                    kThreads);
    for (int thread = 0; thread < kThreads; ++thread) {
      threads.Schedule([&, thread] {
        for (int i = 0; i < kGraphsPerThread; ++i) {
          const absl::Status status = [&]() -> absl::Status {
            switch ((thread + i) % 4) {
              case 0: {
                // The plan of a fusion of a module: built and serialized.
                ABSL_ASSIGN_OR_RETURN(CudnnGraph graph, Compile(spec, i % 2));
                return graph.Serialize().status();
              }
              case 1: {
                // The plans of a fusion that the autotuner asks for: created
                // and not built.
                CudnnGraph graph(ConvolutionGraph(spec));
                return graph.Prepare(dnn_, executor_->GetDeviceDescription(),
                                     {});
              }
              case 2: {
                // A graph that is destroyed while the thread has another one.
                ABSL_ASSIGN_OR_RETURN(CudnnGraph graph, Compile(spec, 0));
                {
                  ABSL_ASSIGN_OR_RETURN(CudnnGraph other, Compile(spec, 1));
                  ABSL_RETURN_IF_ERROR(other.Serialize().status());
                }
                return graph.Serialize().status();
              }
              default:
                // The graph of an executable that is loaded: its plan is built
                // again.
                return Deserialize(proto).status();
            }
          }();
          if (!status.ok()) {
            absl::MutexLock lock(&mutex);
            failures.push_back(status);
          }
        }
      });
    }
    // The destructor of the thread pool waits for the threads.
  }
  EXPECT_THAT(failures, ::testing::IsEmpty());

  // The handles of the device are what they were: a convolution is compiled
  // and run.
  const Convolution conv = MakeConvolution(spec);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<dnn::DnnGraph> graph,
                       Deserialize(proto));
  EXPECT_THAT(Run(*graph, spec, conv, proto.workspace_size()),
              IsOkAndHolds(Pointwise(FloatEq(), conv.expected)));
}

// The same for what the engines do least under a lock of their own: taking
// the plans of a graph out of the state of the handle when the graph is
// destroyed. The graphs of several threads are destroyed at the same moment,
// half of them after they have been serialized, which reads that state.
TEST_F(HipDnnTest, GraphsAreDestroyedOnSeveralThreadsAtOnce) {
  constexpr int kThreads = 8;
  constexpr int kGraphsPerThread = 128;
  const ConvSpec spec;
  // The graphs of each thread, with their plans: what an autotuner has in its
  // hands when it has compiled the plans of the fusions of a module.
  std::vector<std::vector<CudnnGraph>> graphs(kThreads);
  for (std::vector<CudnnGraph>& graphs_of_thread : graphs) {
    for (int i = 0; i < kGraphsPerThread; ++i) {
      ASSERT_OK_AND_ASSIGN(CudnnGraph graph, Compile(spec, i % 2));
      graphs_of_thread.push_back(std::move(graph));
    }
  }

  absl::Mutex mutex;
  std::vector<absl::Status> failures;
  absl::Notification start;
  {
    tsl::thread::ThreadPool threads(tsl::Env::Default(), "hipdnn_graphs",
                                    kThreads);
    for (int thread = 0; thread < kThreads; ++thread) {
      threads.Schedule([&, thread] {
        start.WaitForNotification();
        std::vector<CudnnGraph>& graphs_of_thread = graphs[thread];
        while (!graphs_of_thread.empty()) {
          if (thread % 2 == 0) {
            const absl::Status status =
                graphs_of_thread.back().Serialize().status();
            if (!status.ok()) {
              absl::MutexLock lock(&mutex);
              failures.push_back(status);
            }
          }
          graphs_of_thread.pop_back();
        }
      });
    }
    start.Notify();
  }
  EXPECT_THAT(failures, ::testing::IsEmpty());

  // The state of the handle is intact: a convolution is compiled and run.
  const Convolution conv = MakeConvolution(spec);
  for (const int64_t plan_id : {0, 1}) {
    ASSERT_OK_AND_ASSIGN(const HipDnnGraphProto proto,
                         CompileAndSerialize(spec, plan_id));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<dnn::DnnGraph> graph,
                         Deserialize(proto));
    EXPECT_THAT(Run(*graph, spec, conv, proto.workspace_size()),
                IsOkAndHolds(Pointwise(FloatEq(), conv.expected)));
  }
}

// A graph is executed through the execution handle of its device, which is
// another one than the handle that its plan is built with, and the two are
// guarded by different locks: executing graphs does not wait for a
// compilation. Graphs are executed on several threads, each with a stream of
// its own, while others are compiled and destroyed.
TEST_F(HipDnnTest, ExecutesGraphsWhileOthersAreCompiledAndDestroyed) {
  constexpr int kThreads = 8;
  constexpr int kGraphsPerThread = 24;
  const ConvSpec spec;
  const Convolution conv = MakeConvolution(spec);
  ASSERT_OK_AND_ASSIGN(const HipDnnGraphProto proto,
                       CompileAndSerialize(spec, 0));
  ASSERT_OK_AND_ASSIGN(const HipDnnGraphProto deterministic_proto,
                       CompileAndSerialize(spec, 1));

  absl::Mutex mutex;
  std::vector<absl::Status> failures;
  int wrong_results = 0;
  int executions = 0;
  {
    tsl::thread::ThreadPool threads(tsl::Env::Default(), "hipdnn_graphs",
                                    kThreads);
    for (int thread = 0; thread < kThreads; ++thread) {
      threads.Schedule([&, thread] {
        absl::StatusOr<std::unique_ptr<Stream>> stream =
            executor_->CreateStream();
        if (!stream.ok()) {
          absl::MutexLock lock(&mutex);
          failures.push_back(stream.status());
          return;
        }
        for (int i = 0; i < kGraphsPerThread; ++i) {
          const absl::Status status = [&]() -> absl::Status {
            if (thread % 2 == 0) {
              // Compiles: a graph is built, serialized and destroyed.
              ABSL_ASSIGN_OR_RETURN(CudnnGraph graph, Compile(spec, i % 2));
              return graph.Serialize().status();
            }
            // Runs: the graph of an executable is loaded, executed and
            // destroyed.
            const HipDnnGraphProto& serialized =
                i % 2 == 0 ? proto : deterministic_proto;
            ABSL_ASSIGN_OR_RETURN(std::unique_ptr<dnn::DnnGraph> graph,
                                  Deserialize(serialized));
            ABSL_ASSIGN_OR_RETURN(
                const std::vector<float> result,
                Run(*graph, spec, conv, serialized.workspace_size(), **stream));
            absl::MutexLock lock(&mutex);
            ++executions;
            if (result != conv.expected) {
              ++wrong_results;
            }
            return absl::OkStatus();
          }();
          if (!status.ok()) {
            absl::MutexLock lock(&mutex);
            failures.push_back(status);
          }
        }
      });
    }
  }
  EXPECT_THAT(failures, ::testing::IsEmpty());
  EXPECT_EQ(executions, kThreads / 2 * kGraphsPerThread);
  // The operands are such that the result is exact, see MakeConvolution().
  EXPECT_EQ(wrong_results, 0);
}

// A graph keeps a pointer to the DNN support of its device, whose compilation
// handle it is destroyed with. The DNN support of a device is owned by its
// executor, which the platform keeps for as long as the process runs, so that
// it outlives every graph. This DNN support is one of its own, on the device
// of the executor, which is destroyed while the process goes on: after its
// graphs, as the one of an executor would be. Its handles and the stream of
// its compilation handle go with it, and the device is not affected.
TEST_F(HipDnnTest, DnnSupportIsDestroyedAfterItsGraphs) {
  const ConvSpec spec;
  const Convolution conv = MakeConvolution(spec);
  for (int i = 0; i < 2; ++i) {
    SCOPED_TRACE(i);
    auto dnn = std::make_unique<HipDnnSupport>(executor_);
    ASSERT_OK(dnn->Init());
    ASSERT_OK(CheckHipDnnAvailable(dnn.get()));
    {
      CudnnGraph graph(ConvolutionGraph(spec));
      ASSERT_OK(
          graph.Prepare(dnn.get(), executor_->GetDeviceDescription(), {}));
      ASSERT_OK(graph.Build(dnn.get(), executor_->GetDeviceDescription(), 0));
      ASSERT_OK_AND_ASSIGN(const std::string serialized, graph.Serialize());
      const int64_t workspace_size = graph.WorkspaceSize();
      ASSERT_OK_AND_ASSIGN(
          std::unique_ptr<dnn::DnnGraph> deserialized,
          dnn->DeserializeGraph(*stream_, serialized,
                                /*target_device=*/std::nullopt));
      // A graph is executed through the DNN support of the executor of its
      // stream, whatever DNN support it was built with.
      EXPECT_THAT(Run(*deserialized, spec, conv, workspace_size),
                  IsOkAndHolds(Pointwise(FloatEq(), conv.expected)));
      // A graph that never got a plan.
      CudnnGraph prepared(ConvolutionGraph(spec));
      ASSERT_OK(
          prepared.Prepare(dnn.get(), executor_->GetDeviceDescription(), {}));
    }
    dnn.reset();
  }
  // A DNN support that never created its handles.
  { HipDnnSupport unused(executor_); }

  // The DNN support of the executor works as before.
  ASSERT_OK_AND_ASSIGN(CudnnGraph graph, Compile(spec, 1));
  EXPECT_THAT(Run(graph, spec, conv, graph.WorkspaceSize()),
              IsOkAndHolds(Pointwise(FloatEq(), conv.expected)));
}

// The fusion of a graph has the workspace that the plan of the graph needed
// when the fusion got it. A plan that is built later can need none, and the
// compiler records that when it compiles a fusion again that has its
// workspace already. The fusion is executed with its workspace all the same,
// as the last operand, which the graph has no tensor for.
TEST_F(HipDnnTest, ExecutesWithAWorkspaceThatThePlanDoesNotNeed) {
  // A convolution that MIOpen has not run, see
  // RebuildsAPlainConvolutionWithinASmallerWorkspace.
  static int64_t batch = 40;
  const ConvSpec spec = {.batch = batch++};
  const Convolution conv = MakeConvolution(spec);
  ASSERT_OK_AND_ASSIGN(HipDnnGraphProto proto, CompileAndSerialize(spec, 0));
  const int64_t workspace_size = proto.workspace_size();
  ASSERT_GT(workspace_size, 0);

  proto.set_workspace_size(0);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<dnn::DnnGraph> graph,
                       Deserialize(proto));
  ASSERT_OK_AND_ASSIGN(const Plan plan, PlanOf(*graph));
  EXPECT_EQ(plan.workspace_size, 0);
  EXPECT_THAT(Run(*graph, spec, conv, workspace_size),
              IsOkAndHolds(Pointwise(FloatEq(), conv.expected)));
}

// The tensors of scaled dot product attention over `kAttentionHeads` heads of
// a batch of two sequences of `kSequenceLength` tokens, each a vector of
// `kHeadDimension` numbers: bf16[2, heads, sequence, dimension].
constexpr int64_t kAttentionBatch = 2;
constexpr int64_t kAttentionHeads = 4;
constexpr int64_t kSequenceLength = 64;
constexpr int64_t kHeadDimension = 32;

dnn::MatmulTensorDescriptor AttentionOperand(
    absl::Span<const int64_t> contracting_dimensions) {
  return dnn::MatmulTensorDescriptor::For(
      dnn::DataType::kBF16,
      {kAttentionBatch, kAttentionHeads, kSequenceLength, kHeadDimension},
      /*minor_to_major=*/{3, 2, 1, 0}, /*batch_dims=*/{0, 1},
      contracting_dimensions);
}

dnn::TensorDescriptor AttentionResult() {
  return dnn::TensorDescriptor::For(
      dnn::DataType::kBF16,
      {kAttentionBatch, kAttentionHeads, kSequenceLength, kHeadDimension},
      /*minor_to_major=*/{3, 2, 1, 0});
}

// The sums of the exponentials of the attention scores, which the forward
// graph of a training step keeps for the backward graph.
dnn::TensorDescriptor AttentionStats() {
  return dnn::TensorDescriptor::For(
      dnn::DataType::kFloat,
      {kAttentionBatch, kAttentionHeads, kSequenceLength},
      /*minor_to_major=*/{2, 1, 0});
}

// hipDNN runs scaled dot product attention, forward and backward. The graphs
// are the ones that are built for cuDNN, compiled with the SDPA engine of
// hipDNN, and they survive the round trip to the runtime.
TEST_F(HipDnnTest, CompilesScaledDotProductAttention) {
  for (const bool training : {false, true}) {
    SCOPED_TRACE(absl::StrCat("training: ", training));
    ASSERT_OK_AND_ASSIGN(
        CudnnGraph graph,
        GetCudnnFlashAttentionOperationGraph(
            dnn_, executor_->GetDeviceDescription(),
            AttentionOperand(/*contracting_dimensions=*/{3}),
            AttentionOperand(/*contracting_dimensions=*/{3}),
            AttentionOperand(/*contracting_dimensions=*/{2}), AttentionResult(),
            /*bias_descriptor=*/std::nullopt,
            training ? std::optional(AttentionStats()) : std::nullopt,
            /*page_table_k_descriptor=*/std::nullopt,
            /*page_table_v_descriptor=*/std::nullopt, /*scale=*/1.0,
            /*use_dropout=*/false, /*dropout_rate=*/std::nullopt,
            dnn::FMHAMaskKind::CAUSAL, /*sliding_window_length=*/0,
            /*max_seg_per_batch=*/1, /*score_mod=*/nullptr));
    ASSERT_OK_AND_ASSIGN(HipDnnGraphProto proto, Serialize(graph));
    EXPECT_THAT(proto.plan_name(), Not(HasSubstr(kMIOpenEngine)));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<dnn::DnnGraph> deserialized,
                         Deserialize(proto));
    ASSERT_OK_AND_ASSIGN(const Plan plan, PlanOf(*deserialized));
    EXPECT_EQ(plan.name, proto.plan_name());
    EXPECT_LE(plan.workspace_size, proto.workspace_size());
  }
}

TEST_F(HipDnnTest, CompilesTheGradientOfScaledDotProductAttention) {
  for (const bool deterministic : {false, true}) {
    SCOPED_TRACE(absl::StrCat("deterministic: ", deterministic));
    ASSERT_OK_AND_ASSIGN(
        CudnnGraph graph,
        GetCudnnFlashAttentionBackwardOperationGraph(
            dnn_, executor_->GetDeviceDescription(),
            /*q_desc=*/AttentionOperand(/*contracting_dimensions=*/{2}),
            /*k_desc=*/AttentionOperand(/*contracting_dimensions=*/{2}),
            /*p_desc=*/
            dnn::MatmulTensorDescriptor::For(dnn::DataType::kBF16,
                                             {kAttentionBatch, kAttentionHeads,
                                              kSequenceLength, kSequenceLength},
                                             /*minor_to_major=*/{3, 2, 1, 0},
                                             /*batch_dims=*/{0, 1},
                                             /*contracting_dims=*/{2}),
            /*v_desc=*/AttentionOperand(/*contracting_dimensions=*/{3}),
            /*do_desc=*/AttentionOperand(/*contracting_dimensions=*/{2}),
            /*dq_desc=*/AttentionResult(), /*dk_desc=*/AttentionResult(),
            /*dv_desc=*/AttentionResult(), /*bias_descriptor=*/std::nullopt,
            /*dbias_descriptor=*/std::nullopt, /*dropout_rate=*/std::nullopt,
            /*seed=*/std::nullopt, /*scale=*/1.0, /*use_dropout=*/false,
            /*use_bias=*/false, dnn::FMHAMaskKind::NO_MASK, deterministic,
            /*sliding_window_length=*/0, /*max_seg_per_batch=*/1,
            /*score_mod=*/nullptr));
    ASSERT_OK_AND_ASSIGN(HipDnnGraphProto proto, Serialize(graph));
    EXPECT_EQ(proto.require_determinism(), deterministic);
    EXPECT_THAT(Deserialize(proto), IsOk());
  }
}

// What hipDNN has no engine for is an error of the compilation.
TEST_F(HipDnnTest, DeclinesPagedAttention) {
  const dnn::TensorDescriptor page_table = dnn::TensorDescriptor::For(
      dnn::DataType::kInt32, {kAttentionBatch, 1, 4, 1},
      /*minor_to_major=*/{3, 2, 1, 0});
  EXPECT_THAT(
      GetCudnnFlashAttentionOperationGraph(
          dnn_, executor_->GetDeviceDescription(),
          AttentionOperand(/*contracting_dimensions=*/{3}),
          AttentionOperand(/*contracting_dimensions=*/{3}),
          AttentionOperand(/*contracting_dimensions=*/{2}), AttentionResult(),
          /*bias_descriptor=*/std::nullopt, /*stats_descriptor=*/std::nullopt,
          page_table, page_table, /*scale=*/1.0, /*use_dropout=*/false,
          /*dropout_rate=*/std::nullopt, dnn::FMHAMaskKind::NO_MASK,
          /*sliding_window_length=*/0, /*max_seg_per_batch=*/1,
          /*score_mod=*/nullptr),
      StatusIs(absl::StatusCode::kInternal,
               HasSubstr("HIPDNN_LOG_LEVEL=info")));
}

// The graphs that cuDNN alone has: attention and block scaled dots over FP8.
TEST_F(HipDnnTest, DoesNotSupportTheGraphsOfCudnnOverFp8) {
  const auto fp8_operand = [](absl::Span<const int64_t> contracting_dims) {
    return dnn::MatmulTensorDescriptor::For(
        dnn::DataType::kF8E4M3FN,
        {kAttentionBatch, kAttentionHeads, kSequenceLength, kHeadDimension},
        /*minor_to_major=*/{3, 2, 1, 0}, /*batch_dims=*/{0, 1},
        contracting_dims);
  };
  const dnn::TensorDescriptor fp8_result = dnn::TensorDescriptor::For(
      dnn::DataType::kF8E4M3FN,
      {kAttentionBatch, kAttentionHeads, kSequenceLength, kHeadDimension},
      /*minor_to_major=*/{3, 2, 1, 0});
  EXPECT_THAT(GetCudnnFlashAttentionF8OperationGraph(
                  dnn_, executor_->GetDeviceDescription(), fp8_operand({3}),
                  fp8_operand({3}), fp8_operand({2}), fp8_result,
                  /*stats_descriptor=*/std::nullopt, /*scale=*/1.0,
                  dnn::FMHAMaskKind::NO_MASK),
              StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("FP8")));
  EXPECT_THAT(GetCudnnFlashAttentionBackwardF8OperationGraph(
                  dnn_, executor_->GetDeviceDescription(), fp8_operand({2}),
                  fp8_operand({2}), fp8_operand({2}), fp8_operand({2}),
                  fp8_operand({2}), fp8_result, fp8_result, fp8_result,
                  /*scale=*/1.0, dnn::FMHAMaskKind::NO_MASK),
              StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("FP8")));

  const dnn::TensorDescriptor data = dnn::TensorDescriptor::For(
      dnn::DataType::kF8E4M3FN, {32, 256}, /*minor_to_major=*/{1, 0});
  const dnn::TensorDescriptor scale = dnn::TensorDescriptor::For(
      dnn::DataType::kF8E8M0FNU, {32, 8}, /*minor_to_major=*/{1, 0});
  EXPECT_THAT(GetCudnnBlockScaledDotOperationGraph(
                  dnn_, executor_->GetDeviceDescription(), data, scale, data,
                  scale, dnn::DataType::kFloat, /*block_size=*/32,
                  /*has_global_scale=*/false),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("block scaled dot")));
}

}  // namespace
}  // namespace stream_executor::gpu
