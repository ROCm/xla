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

// The layer norm path of --xla_gpu_enable_hipdnn, without a device: the norm
// rewriter with the planner that asks hipDNN. hipDNN is a fake here; the tests
// that run the real one are in cudnn_norm_rewriter_test.cc.

#include "xla/backends/gpu/hlo/transforms/hipdnn_norm_planner.h"

#include <memory>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/hlo/transforms/cudnn_norm_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/fake_hipdnn.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/rocm/hipdnn_graph_spec.pb.h"
#include "xla/stream_executor/rocm/rocm_hipdnn.h"
#include "xla/tsl/protobuf/dnn.pb.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::SizeIs;

// A layer norm over the last dimension of a [2,4] input.
constexpr absl::string_view kLayerNorm = R"(
  HloModule test

  apply {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    ROOT c = f32[] add(a,b)
  }

  ENTRY test {
    input = f32[2,4] parameter(0)
    input_square = f32[2,4] multiply(input, input)
    c0 = f32[] constant(0)
    input_square_sum = f32[2] reduce(input_square, c0), dimensions={1}, to_apply=apply
    r_nelems = f32[] constant(0.25)
    r_nelems_bcast = f32[2] broadcast(r_nelems), dimensions={}
    input_square_mean = f32[2] multiply(input_square_sum, r_nelems_bcast)
    input_sum = f32[2] reduce(input, c0),dimensions={1}, to_apply=apply
    input_mean = f32[2] multiply(input_sum, r_nelems_bcast)
    input_mean_square = f32[2] multiply(input_mean, input_mean)
    variance = f32[2] subtract(input_square_mean, input_mean_square)
    epsilon = f32[] constant(0.001)
    epsilon_bcast = f32[2] broadcast(epsilon), dimensions={}
    variance_plus_epsilon = f32[2] add(variance, epsilon_bcast)
    norm_factor = f32[2] rsqrt(variance_plus_epsilon)
    norm_factor_bcast = f32[2,4] broadcast(norm_factor), dimensions={0}
    input_mean_bcast = f32[2,4] broadcast(input_mean), dimensions={0}
    input_center = f32[2,4] subtract(input, input_mean_bcast)
    norm = f32[2,4] multiply(norm_factor_bcast, input_center)
    scale = f32[4] parameter(1)
    scale_bcast = f32[2,4] broadcast(scale), dimensions={1}
    norm_scale = f32[2,4] multiply(norm, scale_bcast)
    bias = f32[4] parameter(2)
    bias_broadcast = f32[2,4] broadcast(bias), dimensions={1}
    ROOT out = f32[2,4] add(norm_scale, bias_broadcast)
  })";

const HloInstruction* NormCustomCall(const HloModule& module) {
  for (const HloInstruction* hlo : module.entry_computation()->instructions()) {
    if (IsCustomCallToDnnNorm(*hlo)) {
      return hlo;
    }
  }
  return nullptr;
}

class HipDnnNormPlannerTest : public HloHardwareIndependentTestBase {
 protected:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options =
        HloHardwareIndependentTestBase::GetDebugOptionsForTest();
    debug_options.set_xla_gpu_enable_cudnn_layer_norm(true);
    return debug_options;
  }
};

TEST_F(HipDnnNormPlannerTest, RewritesWithTheEngineAndWorkspaceOfThePlan) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kLayerNorm));
  FakeHipDnn hipdnn(/*workspace_size=*/2048);
  CudnnNormRewriter rewriter(
      HipDnnNormPlanner(&hipdnn, /*require_determinism=*/false));
  EXPECT_THAT(RunHloPass(&rewriter, module.get()), IsOkAndHolds(true));

  const HloInstruction* custom_call = NormCustomCall(*module);
  ASSERT_NE(custom_call, nullptr);
  ASSERT_OK_AND_ASSIGN(const GpuBackendConfig config,
                       custom_call->backend_config<GpuBackendConfig>());
  const CudnnNormBackendConfig& norm_config =
      config.cudnn_norm_backend_config();
  EXPECT_EQ(norm_config.kind(), CudnnNormBackendConfig::LAYER_FWD_INFER);
  // The runtime finds the engine and the scratch space of the plan here.
  EXPECT_EQ(norm_config.algorithm().algo_id(), FakeHipDnn::kEngineId);
  EXPECT_EQ(norm_config.algorithm().workspace_size().value(), 2048);
  EXPECT_EQ(ShapeUtil::ByteSizeOf(custom_call->shape().tuple_shapes().back()),
            2048);

  // hipDNN was asked about the graph the runtime builds for the Custom Call.
  ASSERT_THAT(hipdnn.probed, SizeIs(1));
  const se::gpu::HipDnnGraphSpec& spec = hipdnn.probed[0];
  EXPECT_EQ(spec.name(), "layer_norm_infer");
  EXPECT_THAT(spec.tensors(0).dims(), ElementsAre(2, 4, 1, 1));
  EXPECT_THAT(spec.tensors(1).dims(), ElementsAre(1, 4, 1, 1));
  EXPECT_FLOAT_EQ(
      spec.tensors(spec.nodes(0).layer_norm().epsilon()).constant_f32(),
      0.001f);
  EXPECT_FALSE(hipdnn.probe_requests[0].require_determinism);
}

TEST_F(HipDnnNormPlannerTest, LeavesTheLayerNormAloneWithoutAPlan) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kLayerNorm));
  const std::string before = module->ToString();
  // hipDNN's layer norm engine is not deterministic.
  FakeHipDnn hipdnn([](const se::gpu::HipDnnGraphSpec&,
                       const se::gpu::HipDnnPlanRequest& request)
                        -> absl::StatusOr<se::gpu::HipDnnPlanInfo> {
    if (request.require_determinism) {
      return absl::UnimplementedError("no engine accepts the graph");
    }
    return se::gpu::HipDnnPlanInfo{FakeHipDnn::kEngineId, "FAKE_ENGINE", 0};
  });
  CudnnNormRewriter rewriter(
      HipDnnNormPlanner(&hipdnn, /*require_determinism=*/true));
  EXPECT_THAT(RunHloPass(&rewriter, module.get()), IsOkAndHolds(false));
  EXPECT_EQ(NormCustomCall(*module), nullptr);
  EXPECT_EQ(module->ToString(), before);
  ASSERT_THAT(hipdnn.probe_requests, SizeIs(1));
  EXPECT_TRUE(hipdnn.probe_requests[0].require_determinism);
}

TEST_F(HipDnnNormPlannerTest, UnusableHipDnnIsNotAnError) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kLayerNorm));
  FakeHipDnn hipdnn;
  hipdnn.unavailable = absl::FailedPreconditionError("hipDNN is not available");
  CudnnNormRewriter rewriter(
      HipDnnNormPlanner(&hipdnn, /*require_determinism=*/false));
  EXPECT_THAT(RunHloPass(&rewriter, module.get()), IsOkAndHolds(false));
  EXPECT_EQ(NormCustomCall(*module), nullptr);
}

TEST_F(HipDnnNormPlannerTest, WithoutTheLayerNormFlagNothingIsAsked) {
  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_gpu_enable_cudnn_layer_norm(false);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kLayerNorm, config));
  FakeHipDnn hipdnn;
  CudnnNormRewriter rewriter(
      HipDnnNormPlanner(&hipdnn, /*require_determinism=*/false));
  EXPECT_THAT(RunHloPass(&rewriter, module.get()), IsOkAndHolds(false));
  EXPECT_THAT(hipdnn.probed, IsEmpty());
}

}  // namespace
}  // namespace gpu
}  // namespace xla
