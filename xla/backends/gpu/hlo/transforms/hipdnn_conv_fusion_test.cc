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

// The convolution path of --xla_gpu_enable_hipdnn, without a device: which
// epilogue is fused, how a fusion is described to hipDNN, what the rewriter
// does with hipDNN's answers, and what the fusion compiler stores. hipDNN is a
// fake here; the tests that run the real one are in
// xla/backends/gpu/tests/hipdnn_convolution_test.cc.

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/hlo/transforms/compiled_cudnn_graph_cache.h"
#include "xla/backends/gpu/hlo/transforms/conv_kind_assignment.h"
#include "xla/backends/gpu/hlo/transforms/conv_padding_legalization.h"
#include "xla/backends/gpu/hlo/transforms/conv_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/fake_hipdnn.h"
#include "xla/backends/gpu/hlo/transforms/fusion/conv_fusion_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/hipdnn_conv_fusion_delegate.h"
#include "xla/backends/gpu/hlo/transforms/hipdnn_fusion_compiler.h"
#include "xla/backends/gpu/hlo/transforms/hipdnn_fusion_planner.h"
#include "xla/backends/gpu/hlo/transforms/hipdnn_fusion_utils.h"
#include "xla/backends/gpu/tests/conv_fusion_test_cases.h"
#include "xla/codegen/emitters/computation_fingerprint.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/service/gpu/cudnn_support_utils.h"
#include "xla/service/gpu/gpu_device_info_for_tests.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/rocm/hipdnn_graph_spec.pb.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/rocm/rocm_hipdnn.h"
#include "xla/tsl/protobuf/dnn.pb.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::SizeIs;
using ::tsl::proto_testing::EqualsProto;

// Convolutions the way they look when the fusion step sees them: with a kind,
// after layout assignment and normalization. TYPE is the element type.
constexpr absl::string_view kForwardBiasRelu = R"(
  ENTRY e {
    x = TYPE[2,3,8,8] parameter(0)
    w = TYPE[4,3,3,3] parameter(1)
    b = TYPE[4] parameter(2)
    conv = TYPE[2,4,8,8] convolution(x, w), window={size=3x3 pad=1_1x1_1},
      dim_labels=bf01_oi01->bf01, convolution_kind=fprop
    bb = TYPE[2,4,8,8] broadcast(b), dimensions={1}
    sum = TYPE[2,4,8,8] add(conv, bb)
    zero = TYPE[] constant(0)
    zeros = TYPE[2,4,8,8] broadcast(zero), dimensions={}
    ROOT relu = TYPE[2,4,8,8] maximum(sum, zeros)
  })";

constexpr absl::string_view kForward = R"(
  ENTRY e {
    x = f32[2,3,8,8] parameter(0)
    w = f32[4,3,3,3] parameter(1)
    ROOT conv = f32[2,4,8,8] convolution(x, w), window={size=3x3 pad=1_1x1_1},
      dim_labels=bf01_oi01->bf01, convolution_kind=fprop
  })";

constexpr absl::string_view kInputGradient = R"(
  ENTRY e {
    dy = f32[2,4,8,8] parameter(0)
    w = f32[4,3,3,3] parameter(1)
    ROOT dx = f32[2,3,8,8] convolution(dy, w), window={size=3x3 pad=1_1x1_1},
      dim_labels=bf01_io01->bf01, convolution_kind=dgrad
  })";

constexpr absl::string_view kFilterGradient = R"(
  ENTRY e {
    x = f32[2,3,8,8] parameter(0)
    dy = f32[2,4,8,8] parameter(1)
    ROOT dw = f32[4,3,3,3] convolution(x, dy), window={size=8x8 pad=1_1x1_1},
      dim_labels=fb01_io01->fb01, convolution_kind=wgrad
  })";

std::string WithType(absl::string_view hlo, absl::string_view type) {
  return absl::StrReplaceAll(hlo, {{"TYPE", type}});
}

HloInstruction* FindOpcode(HloModule* module, HloOpcode opcode) {
  return hlo_query::GetFirstInstructionWithOpcode(*module->entry_computation(),
                                                  opcode);
}

// Returns the DNN-library graph fusions of the entry computation.
std::vector<HloFusionInstruction*> DnnFusions(HloModule* module) {
  std::vector<HloFusionInstruction*> fusions;
  for (HloInstruction* hlo : module->entry_computation()->instructions()) {
    if (IsCudnnFusion(*hlo)) {
      fusions.push_back(Cast<HloFusionInstruction>(hlo));
    }
  }
  return fusions;
}

int CountOpcode(const HloComputation& computation, HloOpcode opcode) {
  int count = 0;
  for (const HloInstruction* hlo : computation.instructions()) {
    count += hlo->opcode() == opcode ? 1 : 0;
  }
  return count;
}

class HipDnnConvFusionTest : public HloHardwareIndependentTestBase {
 protected:
  // Fuses the convolutions of `module` for a ROCm device, asking `hipdnn`
  // (nothing if null) through the delegate the compiler uses.
  absl::StatusOr<bool> Fuse(HloModule* module, FakeHipDnn* hipdnn,
                            bool require_determinism = false) {
    HipDnnConvFusionDelegate delegate(hipdnn, require_determinism);
    ConvFusionRewriter rewriter(device_, &delegate);
    return RunHloPass(&rewriter, module);
  }

  const se::DeviceDescription device_ = TestGpuDeviceInfo::AMDMI210DeviceInfo();
};

// ---------------------------------------------------------------------------
// The epilogue.

TEST_F(HipDnnConvFusionTest, MatchesBiasAndRelu) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(WithType(kForwardBiasRelu, "f32")));
  HloInstruction* conv = FindOpcode(module.get(), HloOpcode::kConvolution);
  const std::optional<HipDnnConvEpilogue> epilogue =
      MatchHipDnnConvEpilogue(conv);
  ASSERT_TRUE(epilogue.has_value());
  EXPECT_THAT(epilogue->instructions,
              ElementsAre(FindOpcode(module.get(), HloOpcode::kAdd),
                          FindOpcode(module.get(), HloOpcode::kMaximum)));
  EXPECT_EQ(epilogue->bias_add, FindOpcode(module.get(), HloOpcode::kAdd));
  ASSERT_NE(epilogue->bias_broadcast, nullptr);
  EXPECT_EQ(epilogue->bias_broadcast->operand(0)->name(), "b");
  EXPECT_EQ(epilogue->lower_clip, 0);
  EXPECT_FALSE(epilogue->upper_clip.has_value());
  EXPECT_EQ(epilogue->result(),
            module->entry_computation()->root_instruction());
}

TEST_F(HipDnnConvFusionTest, MatchesRectifiers) {
  struct Case {
    std::string name;
    std::string epilogue;
    float lower_clip;
    std::optional<float> upper_clip;
    int instruction_count;
  };
  for (const Case& test_case : std::vector<Case>{
           {"relu", R"(
              zero = f32[] constant(0)
              zeros = f32[2,4,8,8] broadcast(zero), dimensions={}
              ROOT result = f32[2,4,8,8] maximum(zeros, conv))",
            0, std::nullopt, 1},
           {"relu6", R"(
              zero = f32[] constant(0)
              zeros = f32[2,4,8,8] broadcast(zero), dimensions={}
              relu = f32[2,4,8,8] maximum(conv, zeros)
              six = f32[] constant(6)
              sixes = f32[2,4,8,8] broadcast(six), dimensions={}
              ROOT result = f32[2,4,8,8] minimum(relu, sixes))",
            0, 6, 2},
           {"clamp", R"(
              lo = f32[] constant(-0.5)
              hi = f32[] constant(2)
              ROOT result = f32[2,4,8,8] clamp(lo, conv, hi))",
            -0.5, 2, 1},
           // An upper clip below the lower one is no clipped rectifier: only
           // the maximum belongs to the epilogue.
           {"minimum_below_maximum", R"(
              one = f32[] constant(1)
              ones = f32[2,4,8,8] broadcast(one), dimensions={}
              relu = f32[2,4,8,8] maximum(conv, ones)
              zero = f32[] constant(0)
              zeros = f32[2,4,8,8] broadcast(zero), dimensions={}
              ROOT result = f32[2,4,8,8] minimum(relu, zeros))",
            1, std::nullopt, 1},
       }) {
    SCOPED_TRACE(test_case.name);
    const std::string hlo = absl::StrCat(R"(
      ENTRY e {
        x = f32[2,3,8,8] parameter(0)
        w = f32[4,3,3,3] parameter(1)
        conv = f32[2,4,8,8] convolution(x, w), window={size=3x3 pad=1_1x1_1},
          dim_labels=bf01_oi01->bf01, convolution_kind=fprop)",
                                         test_case.epilogue, "\n}");
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(hlo));
    const std::optional<HipDnnConvEpilogue> epilogue = MatchHipDnnConvEpilogue(
        FindOpcode(module.get(), HloOpcode::kConvolution));
    ASSERT_TRUE(epilogue.has_value());
    EXPECT_EQ(epilogue->bias_add, nullptr);
    EXPECT_EQ(epilogue->lower_clip, test_case.lower_clip);
    EXPECT_EQ(epilogue->upper_clip, test_case.upper_clip);
    EXPECT_THAT(epilogue->instructions, SizeIs(test_case.instruction_count));
  }
}

TEST_F(HipDnnConvFusionTest, DoesNotMatchOtherEpilogues) {
  struct Case {
    std::string name;
    std::string kind;
    std::string epilogue;
  };
  for (const Case& test_case : std::vector<Case>{
           // hipDNN's convolution engines fuse a bias only with a rectifier.
           {"bias_without_rectifier", "fprop", R"(
              b = f32[4] parameter(2)
              bb = f32[2,4,8,8] broadcast(b), dimensions={1}
              ROOT result = f32[2,4,8,8] add(conv, bb))"},
           {"tanh", "fprop", "ROOT result = f32[2,4,8,8] tanh(conv)"},
           // The convolution is needed elsewhere as well.
           {"second_user", "fprop", R"(
              zero = f32[] constant(0)
              zeros = f32[2,4,8,8] broadcast(zero), dimensions={}
              relu = f32[2,4,8,8] maximum(conv, zeros)
              ROOT result = f32[2,4,8,8] add(relu, conv))"},
           // A value per row is not a bias.
           {"broadcast_along_another_dimension", "fprop", R"(
              b = f32[8] parameter(2)
              bb = f32[2,4,8,8] broadcast(b), dimensions={2}
              sum = f32[2,4,8,8] add(conv, bb)
              zero = f32[] constant(0)
              zeros = f32[2,4,8,8] broadcast(zero), dimensions={}
              ROOT result = f32[2,4,8,8] maximum(sum, zeros))"},
           {"bound_that_is_not_constant", "fprop", R"(
              bound = f32[2,4,8,8] parameter(2)
              ROOT result = f32[2,4,8,8] maximum(conv, bound))"},
           {"infinite_bound", "fprop", R"(
              bound = f32[] constant(-inf)
              bounds = f32[2,4,8,8] broadcast(bound), dimensions={}
              ROOT result = f32[2,4,8,8] maximum(conv, bounds))"},
           // The engines fuse the epilogue with forward convolutions only.
           {"gradient", "dgrad", R"(
              zero = f32[] constant(0)
              zeros = f32[2,4,8,8] broadcast(zero), dimensions={}
              ROOT result = f32[2,4,8,8] maximum(conv, zeros))"},
       }) {
    SCOPED_TRACE(test_case.name);
    const std::string hlo =
        absl::StrCat(R"(
      ENTRY e {
        x = f32[2,4,8,8] parameter(0)
        w = f32[4,4,3,3] parameter(1)
        conv = f32[2,4,8,8] convolution(x, w), window={size=3x3 pad=1_1x1_1},
          dim_labels=bf01_oi01->bf01, convolution_kind=)",
                     test_case.kind, "\n", test_case.epilogue, "\n}");
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(hlo));
    EXPECT_FALSE(MatchHipDnnConvEpilogue(
                     FindOpcode(module.get(), HloOpcode::kConvolution))
                     .has_value());
  }
}

TEST_F(HipDnnConvFusionTest, MatchesBiasesWithOneElementPerFeature) {
  // The bias may come in any shape that has one element per output feature,
  // and on either side of the addition.
  constexpr absl::string_view kHlo = R"(
    ENTRY e {
      x = f32[1,3,8,8] parameter(0)
      w = f32[4,3,3,3] parameter(1)
      b = f32[1,4] parameter(2)
      conv = f32[1,4,8,8] convolution(x, w), window={size=3x3 pad=1_1x1_1},
        dim_labels=bf01_oi01->bf01, convolution_kind=fprop
      bb = f32[1,4,8,8] broadcast(b), dimensions={0,1}
      sum = f32[1,4,8,8] add(bb, conv)
      zero = f32[] constant(0)
      zeros = f32[1,4,8,8] broadcast(zero), dimensions={}
      ROOT relu = f32[1,4,8,8] maximum(sum, zeros)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const std::optional<HipDnnConvEpilogue> epilogue = MatchHipDnnConvEpilogue(
      FindOpcode(module.get(), HloOpcode::kConvolution));
  ASSERT_TRUE(epilogue.has_value());
  ASSERT_NE(epilogue->bias_broadcast, nullptr);
  EXPECT_EQ(epilogue->bias_broadcast->operand(0)->name(), "b");
}

// ---------------------------------------------------------------------------
// The fusions the shared rewriter builds for a ROCm device.

TEST_F(HipDnnConvFusionTest, RewriterFusesTheHipDnnEpilogueOnRocm) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(WithType(kForwardBiasRelu, "f32")));
  ConvFusionRewriter rewriter(device_);
  EXPECT_THAT(RunHloPass(&rewriter, module.get()), IsOkAndHolds(true));

  const std::vector<HloFusionInstruction*> fusions = DnnFusions(module.get());
  ASSERT_THAT(fusions, SizeIs(1));
  const HloFusionInstruction* fusion = fusions[0];
  EXPECT_EQ(module->entry_computation()->root_instruction(), fusion);
  EXPECT_EQ(fusion->fusion_kind(), HloInstruction::FusionKind::kCustom);
  // The convolution operands and the bias are the operands of the fusion;
  // the bound of the rectifier is a constant inside.
  ASSERT_EQ(fusion->operand_count(), 3);
  EXPECT_EQ(fusion->operand(0)->name(), "x");
  EXPECT_EQ(fusion->operand(1)->name(), "w");
  EXPECT_EQ(fusion->operand(2)->name(), "b");
  const HloComputation& fused = *fusion->fused_instructions_computation();
  EXPECT_EQ(CountOpcode(fused, HloOpcode::kConvolution), 1);
  EXPECT_EQ(CountOpcode(fused, HloOpcode::kAdd), 1);
  EXPECT_EQ(CountOpcode(fused, HloOpcode::kMaximum), 1);
  EXPECT_EQ(CountOpcode(fused, HloOpcode::kConstant), 1);
  EXPECT_EQ(fused.root_instruction()->opcode(), HloOpcode::kMaximum);
}

TEST_F(HipDnnConvFusionTest, RewriterLeavesOtherEpiloguesOutsideOnRocm) {
  // cuDNN fuses this epilogue for a channels-last convolution on CUDA.
  // hipDNN's engines do not: the convolution is fused alone.
  constexpr absl::string_view kHlo = R"(
    ENTRY e {
      x = f32[2,8,8,3] parameter(0)
      w = f32[4,3,3,3] parameter(1)
      conv = f32[2,8,8,4] convolution(x, w), window={size=3x3 pad=1_1x1_1},
        dim_labels=b01f_o01i->b01f, convolution_kind=fprop
      half = f32[] constant(0.5)
      halves = f32[2,8,8,4] broadcast(half), dimensions={}
      scaled = f32[2,8,8,4] multiply(conv, halves)
      ROOT result = f32[2,8,8,4] tanh(scaled)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  ConvFusionRewriter rewriter(device_);
  EXPECT_THAT(RunHloPass(&rewriter, module.get()), IsOkAndHolds(true));
  const std::vector<HloFusionInstruction*> fusions = DnnFusions(module.get());
  ASSERT_THAT(fusions, SizeIs(1));
  EXPECT_EQ(fusions[0]->fused_expression_root()->opcode(),
            HloOpcode::kConvolution);
  EXPECT_EQ(module->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kTanh);
}

TEST_F(HipDnnConvFusionTest, RewriterLeavesConvolutionsWithoutKindAlone) {
  const std::string hlo = absl::StrReplaceAll(
      WithType(kForwardBiasRelu, "f32"), {{", convolution_kind=fprop", ""}});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));
  FakeHipDnn hipdnn;
  EXPECT_THAT(Fuse(module.get(), &hipdnn), IsOkAndHolds(false));
  EXPECT_THAT(DnnFusions(module.get()), IsEmpty());
  EXPECT_THAT(hipdnn.probed, IsEmpty());
}

// ---------------------------------------------------------------------------
// What hipDNN's answers do to the fusions.

TEST_F(HipDnnConvFusionTest, AcceptedFusionRecordsTheEngine) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(WithType(kForwardBiasRelu, "f32")));
  FakeHipDnn hipdnn;
  EXPECT_THAT(Fuse(module.get(), &hipdnn), IsOkAndHolds(true));

  const std::vector<HloFusionInstruction*> fusions = DnnFusions(module.get());
  ASSERT_THAT(fusions, SizeIs(1));
  ASSERT_OK_AND_ASSIGN(const GpuBackendConfig config,
                       fusions[0]->backend_config<GpuBackendConfig>());
  EXPECT_EQ(config.fusion_backend_config().cudnn_fusion_config().plan_id(),
            FakeHipDnn::kEngineId);
  // hipDNN was asked once, about the graph with the epilogue.
  ASSERT_THAT(hipdnn.probed, SizeIs(1));
  EXPECT_EQ(hipdnn.probed[0].name(), "conv_fprop_bias_relu");
  EXPECT_FALSE(hipdnn.probe_requests[0].require_determinism);
  EXPECT_FALSE(hipdnn.probe_requests[0].engine_id.has_value());
  // No convolution custom call: MIOpen is not involved.
  EXPECT_EQ(FindOpcode(module.get(), HloOpcode::kCustomCall), nullptr);
}

TEST_F(HipDnnConvFusionTest, DeterminismIsPartOfTheQuestion) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kForward));
  FakeHipDnn hipdnn;
  EXPECT_THAT(Fuse(module.get(), &hipdnn, /*require_determinism=*/true),
              IsOkAndHolds(true));
  ASSERT_THAT(hipdnn.probe_requests, SizeIs(1));
  EXPECT_TRUE(hipdnn.probe_requests[0].require_determinism);
  const std::vector<HloFusionInstruction*> fusions = DnnFusions(module.get());
  ASSERT_THAT(fusions, SizeIs(1));
  ASSERT_OK_AND_ASSIGN(const GpuBackendConfig config,
                       fusions[0]->backend_config<GpuBackendConfig>());
  EXPECT_EQ(config.fusion_backend_config().cudnn_fusion_config().plan_id(),
            FakeHipDnn::kDeterministicEngineId);
}

TEST_F(HipDnnConvFusionTest, RejectedEpilogueLeavesTheConvolutionToHipDnn) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(WithType(kForwardBiasRelu, "f32")));
  // An engine for convolutions, none for anything fused with them.
  FakeHipDnn hipdnn([](const se::gpu::HipDnnGraphSpec& spec,
                       const se::gpu::HipDnnPlanRequest&)
                        -> absl::StatusOr<se::gpu::HipDnnPlanInfo> {
    if (spec.nodes_size() > 1) {
      return absl::UnimplementedError("no engine accepts the graph");
    }
    return se::gpu::HipDnnPlanInfo{FakeHipDnn::kEngineId, "FAKE_ENGINE", 0};
  });
  EXPECT_THAT(Fuse(module.get(), &hipdnn), IsOkAndHolds(true));

  ASSERT_THAT(hipdnn.probed, SizeIs(2));
  EXPECT_EQ(hipdnn.probed[0].name(), "conv_fprop_bias_relu");
  EXPECT_EQ(hipdnn.probed[1].name(), "conv_fprop");
  const std::vector<HloFusionInstruction*> fusions = DnnFusions(module.get());
  ASSERT_THAT(fusions, SizeIs(1));
  EXPECT_EQ(fusions[0]->fused_expression_root()->opcode(),
            HloOpcode::kConvolution);
  EXPECT_EQ(fusions[0]->operand_count(), 2);
  // The bias and the rectifier stay where they were.
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kMaximum);
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kAdd);
  EXPECT_EQ(root->operand(0)->operand(0), fusions[0]);
  // The fusion that was turned down is gone: the module has the entry
  // computation and one fused computation.
  EXPECT_EQ(module->computation_count(), 2);
}

TEST_F(HipDnnConvFusionTest, RejectedConvolutionGoesBackToMIOpen) {
  for (const std::string& hlo :
       {std::string(kForward), std::string(kInputGradient),
        std::string(kFilterGradient), WithType(kForwardBiasRelu, "f32")}) {
    SCOPED_TRACE(hlo);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(hlo));
    FakeHipDnn hipdnn(
        [](const se::gpu::HipDnnGraphSpec&, const se::gpu::HipDnnPlanRequest&)
            -> absl::StatusOr<se::gpu::HipDnnPlanInfo> {
          return absl::UnimplementedError("no engine accepts the graph");
        });
    EXPECT_THAT(Fuse(module.get(), &hipdnn), IsOkAndHolds(true));

    EXPECT_THAT(DnnFusions(module.get()), IsEmpty());
    EXPECT_EQ(FindOpcode(module.get(), HloOpcode::kConvolution), nullptr);
    const HloInstruction* custom_call =
        FindOpcode(module.get(), HloOpcode::kCustomCall);
    ASSERT_NE(custom_call, nullptr);
    EXPECT_TRUE(IsCustomCallToDnnConvolution(*custom_call));
    // No trace of the fusions that were tried.
    EXPECT_EQ(module->computation_count(), 1);
  }
}

TEST_F(HipDnnConvFusionTest, EveryConvolutionGoesBackWithoutHipDnn) {
  // No hipDNN to ask: a compilation without a device, or a hipDNN that could
  // not be created.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(WithType(kForwardBiasRelu, "f32")));
  EXPECT_THAT(Fuse(module.get(), /*hipdnn=*/nullptr), IsOkAndHolds(true));
  EXPECT_THAT(DnnFusions(module.get()), IsEmpty());
  const HloInstruction* custom_call =
      FindOpcode(module.get(), HloOpcode::kCustomCall);
  ASSERT_NE(custom_call, nullptr);
  EXPECT_EQ(custom_call->custom_call_target(), kCudnnConvForwardCallTarget);
}

TEST_F(HipDnnConvFusionTest, UnusableHipDnnIsNotAnError) {
  // The library cannot be loaded, or fails in a way nobody expected: the
  // convolution has MIOpen to fall back to, so the compilation goes on.
  for (const absl::Status& status :
       {absl::FailedPreconditionError("hipDNN is not available"),
        absl::InternalError("hipDNN: unexpected failure")}) {
    SCOPED_TRACE(status.ToString());
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(kForward));
    FakeHipDnn hipdnn;
    hipdnn.unavailable = status;
    EXPECT_THAT(Fuse(module.get(), &hipdnn), IsOkAndHolds(true));
    EXPECT_THAT(DnnFusions(module.get()), IsEmpty());
    EXPECT_NE(FindOpcode(module.get(), HloOpcode::kCustomCall), nullptr);
  }
}

// ---------------------------------------------------------------------------
// With measurements: an epilogue is fused where that is faster.

// A hipDNN that runs a convolution in `conv_ms` and a convolution with its
// epilogue in `fused_ms`, when it is asked to measure.
FakeHipDnn::Planner TimedPlanner(double fused_ms, double conv_ms) {
  return [=](const se::gpu::HipDnnGraphSpec& spec,
             const se::gpu::HipDnnPlanRequest& request)
             -> absl::StatusOr<se::gpu::HipDnnPlanInfo> {
    se::gpu::HipDnnPlanInfo plan{FakeHipDnn::kEngineId, "FAKE_ENGINE", 0};
    if (request.measure) {
      plan.execution_ms = spec.nodes_size() > 1 ? fused_ms : conv_ms;
    }
    return plan;
  };
}

class HipDnnMeasuredConvFusionTest : public HipDnnConvFusionTest {
 protected:
  // Fuses kForwardBiasRelu with a delegate that measures.
  void FuseMeasured(FakeHipDnn* hipdnn,
                    const se::gpu::HipDnnMeasurementCache& cache = {}) {
    ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(
                                      WithType(kForwardBiasRelu, "f32")));
    delegate_ = std::make_unique<HipDnnConvFusionDelegate>(
        hipdnn, /*require_determinism=*/false, /*measure=*/true,
        /*allocator=*/nullptr, cache);
    ConvFusionRewriter rewriter(device_, delegate_.get());
    EXPECT_THAT(RunHloPass(&rewriter, module_.get()), IsOkAndHolds(true));
  }

  // Whether the one fusion of the module has the epilogue.
  bool EpilogueIsFused() {
    const std::vector<HloFusionInstruction*> fusions =
        DnnFusions(module_.get());
    EXPECT_THAT(fusions, SizeIs(1));
    return !fusions.empty() &&
           fusions[0]->fused_expression_root()->opcode() == HloOpcode::kMaximum;
  }

  // The result of the convolution of kForwardBiasRelu: f32[2,4,8,8].
  static constexpr int64_t kConvResultBytes = 2 * 4 * 8 * 8 * 4;

  std::unique_ptr<HloModule> module_;
  std::unique_ptr<HipDnnConvFusionDelegate> delegate_;
};

TEST_F(HipDnnMeasuredConvFusionTest, EpilogueIsFusedWhereThatIsNotSlower) {
  // The epilogue costs 0.2 ms as a kernel of its own. Fused it costs 0.1 ms.
  FakeHipDnn hipdnn(TimedPlanner(/*fused_ms=*/1.0, /*conv_ms=*/0.9));
  hipdnn.copy_ms = 0.2;
  FuseMeasured(&hipdnn);
  EXPECT_TRUE(EpilogueIsFused());
  EXPECT_EQ(delegate_->accepted_fusions(), 1);
  EXPECT_EQ(delegate_->slower_epilogues(), 0);
  EXPECT_EQ(delegate_->unfused_convolutions(), 0);

  // hipDNN measured the fusion, then the convolution it would run without
  // the epilogue, and what moving the result of the convolution costs.
  ASSERT_THAT(hipdnn.probed, SizeIs(2));
  EXPECT_EQ(hipdnn.probed[0].name(), "conv_fprop_bias_relu");
  EXPECT_EQ(hipdnn.probed[1].name(), "conv_fprop");
  for (const se::gpu::HipDnnPlanRequest& request : hipdnn.probe_requests) {
    EXPECT_TRUE(request.measure);
    EXPECT_FALSE(request.engine_id.has_value());
    // Nothing says where to keep the measurements.
    EXPECT_THAT(request.cache.directory, IsEmpty());
  }
  EXPECT_THAT(hipdnn.copies_measured, ElementsAre(kConvResultBytes));
  EXPECT_THAT(hipdnn.copy_cache.directory, IsEmpty());
}

TEST_F(HipDnnMeasuredConvFusionTest, MeasurementsAreKeptWhereTheCompilerSays) {
  FakeHipDnn hipdnn(TimedPlanner(/*fused_ms=*/1.0, /*conv_ms=*/0.9));
  hipdnn.copy_ms = 0.2;
  se::gpu::HipDnnMeasurementCache cache;
  cache.directory = "/kept";
  cache.write = false;
  FuseMeasured(&hipdnn, cache);
  EXPECT_TRUE(EpilogueIsFused());

  // All three measurements of the decision: the fusion, its convolution and
  // the copy.
  ASSERT_THAT(hipdnn.probe_requests, SizeIs(2));
  for (const se::gpu::HipDnnPlanRequest& request : hipdnn.probe_requests) {
    EXPECT_EQ(request.cache.directory, "/kept");
    EXPECT_TRUE(request.cache.read);
    EXPECT_FALSE(request.cache.write);
  }
  EXPECT_THAT(hipdnn.copies_measured, ElementsAre(kConvResultBytes));
  EXPECT_EQ(hipdnn.copy_cache.directory, "/kept");
  EXPECT_FALSE(hipdnn.copy_cache.write);
}

TEST_F(HipDnnMeasuredConvFusionTest, EpilogueIsLeftToXlaWhereThatIsFaster) {
  // hipDNN is slow with the epilogue: 1.1 ms more, for what XLA does in
  // 0.2 ms.
  FakeHipDnn hipdnn(TimedPlanner(/*fused_ms=*/2.0, /*conv_ms=*/0.9));
  hipdnn.copy_ms = 0.2;
  FuseMeasured(&hipdnn);
  EXPECT_FALSE(EpilogueIsFused());
  EXPECT_EQ(delegate_->accepted_fusions(), 1);
  EXPECT_EQ(delegate_->slower_epilogues(), 1);
  EXPECT_EQ(delegate_->unfused_convolutions(), 0);

  // The convolution is still hipDNN's, with the engine it measured.
  const std::vector<HloFusionInstruction*> fusions = DnnFusions(module_.get());
  ASSERT_THAT(fusions, SizeIs(1));
  EXPECT_EQ(fusions[0]->operand_count(), 2);
  ASSERT_OK_AND_ASSIGN(const GpuBackendConfig config,
                       fusions[0]->backend_config<GpuBackendConfig>());
  EXPECT_EQ(config.fusion_backend_config().cudnn_fusion_config().plan_id(),
            FakeHipDnn::kEngineId);
  // The bias and the rectifier stay where they were.
  const HloInstruction* root = module_->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kMaximum);
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kAdd);
  EXPECT_EQ(root->operand(0)->operand(0), fusions[0]);
  EXPECT_EQ(FindOpcode(module_.get(), HloOpcode::kCustomCall), nullptr);

  // The rewriter offers the convolution alone after the fusion was turned
  // down: the same graph hipDNN was asked about for the comparison.
  ASSERT_THAT(hipdnn.probed, SizeIs(3));
  EXPECT_EQ(hipdnn.probed[0].name(), "conv_fprop_bias_relu");
  EXPECT_THAT(hipdnn.probed[1], EqualsProto(hipdnn.probed[2]));
  EXPECT_EQ(hipdnn.probed[2].name(), "conv_fprop");
}

TEST_F(HipDnnMeasuredConvFusionTest, NothingRememberedNothingDecided) {
  // The delegate first asks what is remembered of the fusion. Nothing is.
  FakeHipDnn hipdnn(TimedPlanner(/*fused_ms=*/2.0, /*conv_ms=*/0.9));
  hipdnn.copy_ms = 0.2;
  FuseMeasured(&hipdnn);
  EXPECT_FALSE(EpilogueIsFused());
  ASSERT_THAT(hipdnn.remembered_probes, SizeIs(1));
  EXPECT_EQ(hipdnn.remembered_probes[0].name(), "conv_fprop_bias_relu");
  // So the fusion is measured, as above.
  ASSERT_THAT(hipdnn.probed, SizeIs(3));
  EXPECT_EQ(hipdnn.probed[0].name(), "conv_fprop_bias_relu");
}

TEST_F(HipDnnMeasuredConvFusionTest,
       ASlowerEpilogueThatIsRememberedNeedsNoPlan) {
  // The fusion and its convolution were measured before: by this process, or
  // by one that kept what it measured.
  FakeHipDnn hipdnn(TimedPlanner(/*fused_ms=*/2.0, /*conv_ms=*/0.9));
  hipdnn.copy_ms = 0.2;
  hipdnn.remembers = true;
  FuseMeasured(&hipdnn);
  EXPECT_FALSE(EpilogueIsFused());
  EXPECT_EQ(delegate_->accepted_fusions(), 1);
  EXPECT_EQ(delegate_->slower_epilogues(), 1);
  EXPECT_EQ(delegate_->unfused_convolutions(), 0);

  // What is remembered of the two settled it.
  ASSERT_THAT(hipdnn.remembered_probes, SizeIs(2));
  EXPECT_EQ(hipdnn.remembered_probes[0].name(), "conv_fprop_bias_relu");
  EXPECT_EQ(hipdnn.remembered_probes[1].name(), "conv_fprop");
  // hipDNN was never asked for a plan of the fusion, only for the one of the
  // convolution it runs.
  ASSERT_THAT(hipdnn.probed, SizeIs(1));
  EXPECT_EQ(hipdnn.probed[0].name(), "conv_fprop");
  EXPECT_FALSE(hipdnn.probe_requests[0].remembered_only);
  EXPECT_THAT(hipdnn.copies_measured, ElementsAre(kConvResultBytes));
}

TEST_F(HipDnnMeasuredConvFusionTest, AFasterEpilogueThatIsRememberedIsPlanned) {
  FakeHipDnn hipdnn(TimedPlanner(/*fused_ms=*/1.0, /*conv_ms=*/0.9));
  hipdnn.copy_ms = 0.2;
  hipdnn.remembers = true;
  FuseMeasured(&hipdnn);
  EXPECT_TRUE(EpilogueIsFused());
  EXPECT_EQ(delegate_->accepted_fusions(), 1);
  EXPECT_EQ(delegate_->slower_epilogues(), 0);
  ASSERT_THAT(hipdnn.remembered_probes, SizeIs(2));
  // The fusion it keeps is one hipDNN has a plan for now.
  ASSERT_THAT(hipdnn.probed, SizeIs(2));
  EXPECT_EQ(hipdnn.probed[0].name(), "conv_fprop_bias_relu");
  EXPECT_EQ(hipdnn.probed[1].name(), "conv_fprop");
}

TEST_F(HipDnnMeasuredConvFusionTest, EqualTimesKeepTheEpilogueInHipDnn) {
  FakeHipDnn hipdnn(TimedPlanner(/*fused_ms=*/1.25, /*conv_ms=*/1.0));
  hipdnn.copy_ms = 0.25;
  FuseMeasured(&hipdnn);
  EXPECT_TRUE(EpilogueIsFused());
}

TEST_F(HipDnnMeasuredConvFusionTest, ACopyThatCannotBeMeasuredCountsAsFree) {
  // Nothing to say what the epilogue costs outside of hipDNN: the fusion has
  // to be as fast as the convolution alone to be kept.
  FakeHipDnn slower(TimedPlanner(/*fused_ms=*/1.0, /*conv_ms=*/0.9));
  slower.copy_ms = absl::ResourceExhaustedError("no device memory");
  FuseMeasured(&slower);
  EXPECT_FALSE(EpilogueIsFused());
  EXPECT_EQ(delegate_->slower_epilogues(), 1);

  FakeHipDnn as_fast(TimedPlanner(/*fused_ms=*/0.9, /*conv_ms=*/0.9));
  as_fast.copy_ms = absl::ResourceExhaustedError("no device memory");
  FuseMeasured(&as_fast);
  EXPECT_TRUE(EpilogueIsFused());
}

TEST_F(HipDnnMeasuredConvFusionTest, NothingToCompareWithKeepsTheEpilogue) {
  // hipDNN only has an engine for the convolution together with its
  // epilogue.
  FakeHipDnn only_fused([](const se::gpu::HipDnnGraphSpec& spec,
                           const se::gpu::HipDnnPlanRequest&)
                            -> absl::StatusOr<se::gpu::HipDnnPlanInfo> {
    if (spec.nodes_size() == 1) {
      return absl::UnimplementedError("no engine accepts the graph");
    }
    se::gpu::HipDnnPlanInfo plan{FakeHipDnn::kEngineId, "FAKE_ENGINE", 0};
    plan.execution_ms = 5.0;
    return plan;
  });
  FuseMeasured(&only_fused);
  EXPECT_TRUE(EpilogueIsFused());
  EXPECT_THAT(only_fused.copies_measured, IsEmpty());

  // The graphs could not be measured (see HipDnnPlanRequest::measure): the
  // plans have no times, and hipDNN's epilogue is taken as without
  // measurements.
  FakeHipDnn untimed;
  FuseMeasured(&untimed);
  EXPECT_TRUE(EpilogueIsFused());
  ASSERT_THAT(untimed.probed, SizeIs(1));
  EXPECT_TRUE(untimed.probe_requests[0].measure);
  EXPECT_THAT(untimed.copies_measured, IsEmpty());
}

TEST_F(HipDnnMeasuredConvFusionTest,
       ConvolutionsWithoutEpilogueAreNotCompared) {
  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(kForward));
  FakeHipDnn hipdnn(TimedPlanner(/*fused_ms=*/2.0, /*conv_ms=*/0.9));
  HipDnnConvFusionDelegate delegate(&hipdnn, /*require_determinism=*/false,
                                    /*measure=*/true);
  ConvFusionRewriter rewriter(device_, &delegate);
  EXPECT_THAT(RunHloPass(&rewriter, module_.get()), IsOkAndHolds(true));
  EXPECT_THAT(DnnFusions(module_.get()), SizeIs(1));
  ASSERT_THAT(hipdnn.probed, SizeIs(1));
  EXPECT_TRUE(hipdnn.probe_requests[0].measure);
  EXPECT_THAT(hipdnn.copies_measured, IsEmpty());
  EXPECT_EQ(delegate.slower_epilogues(), 0);
}

// The custom call a convolution goes back to is the one ConvRewriter would
// have made of it, had hipDNN never been asked: same target, operands, window,
// dimension numbers and group count.
TEST_F(HipDnnConvFusionTest, FallbackMatchesTheCustomCallOfConvRewriter) {
  struct Case {
    std::string name;
    std::string hlo;
  };
  // Convolutions without a kind, in the dimension order the device runs them
  // in, so that the same module can take both paths.
  for (const Case& test_case : std::vector<Case>{
           {"forward", R"(
  ENTRY e {
    x = f32[2,3,8,8] parameter(0)
    w = f32[4,3,3,3] parameter(1)
    ROOT conv = f32[2,4,8,8] convolution(x, w),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_oi01->bf01
  })"},
           {"forward_strided_dilated", R"(
  ENTRY e {
    x = f32[2,3,9,9] parameter(0)
    w = f32[4,3,3,3] parameter(1)
    ROOT conv = f32[2,4,3,3] convolution(x, w),
      window={size=3x3 stride=2x2 rhs_dilate=2x2}, dim_labels=bf01_oi01->bf01
  })"},
           // Uneven padding is made explicit on both paths.
           {"forward_uneven_padding", R"(
  ENTRY e {
    x = f32[2,3,8,8] parameter(0)
    w = f32[4,3,3,3] parameter(1)
    ROOT conv = f32[2,4,4,4] convolution(x, w),
      window={size=3x3 stride=2x2 pad=0_1x0_1}, dim_labels=bf01_oi01->bf01
  })"},
           {"forward_grouped", R"(
  ENTRY e {
    x = f32[2,4,8,8] parameter(0)
    w = f32[6,2,3,3] parameter(1)
    ROOT conv = f32[2,6,8,8] convolution(x, w),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_oi01->bf01,
      feature_group_count=2
  })"},
           {"input_gradient", R"(
  ENTRY e {
    dy = f32[2,4,8,8] parameter(0)
    w = f32[4,3,3,3] parameter(1)
    rev = f32[4,3,3,3] reverse(w), dimensions={2,3}
    ROOT dx = f32[2,3,8,8] convolution(dy, rev),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_io01->bf01
  })"},
           {"input_gradient_strided", R"(
  ENTRY e {
    dy = f32[2,4,4,4] parameter(0)
    w = f32[4,3,3,3] parameter(1)
    rev = f32[4,3,3,3] reverse(w), dimensions={2,3}
    ROOT dx = f32[2,3,9,9] convolution(dy, rev),
      window={size=3x3 pad=2_2x2_2 lhs_dilate=2x2}, dim_labels=bf01_io01->bf01
  })"},
           {"filter_gradient", R"(
  ENTRY e {
    x = f32[2,3,8,8] parameter(0)
    dy = f32[2,4,8,8] parameter(1)
    ROOT dw = f32[4,3,3,3] convolution(x, dy),
      window={size=8x8 pad=1_1x1_1}, dim_labels=fb01_io01->fb01
  })"},
           {"filter_gradient_strided", R"(
  ENTRY e {
    x = f32[2,3,9,9] parameter(0)
    dy = f32[2,4,4,4] parameter(1)
    ROOT dw = f32[4,3,3,3] convolution(x, dy),
      window={size=4x4 rhs_dilate=2x2}, dim_labels=fb01_io01->fb01
  })"},
       }) {
    SCOPED_TRACE(test_case.name);
    const se::GpuComputeCapability rocm{se::RocmComputeCapability("gfx942")};

    // Without hipDNN.
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> reference,
                         ParseAndReturnVerifiedModule(test_case.hlo));
    ConvRewriter conv_rewriter(rocm);
    ASSERT_THAT(RunHloPass(&conv_rewriter, reference.get()),
                IsOkAndHolds(true));
    ConvPaddingLegalization legalization;
    ASSERT_THAT(RunHloPass(&legalization, reference.get()), IsOk());

    // With a hipDNN that takes nothing.
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(test_case.hlo));
    ConvKindAssignment kind_assignment(rocm);
    ASSERT_THAT(RunHloPass(&kind_assignment, module.get()), IsOkAndHolds(true));
    ASSERT_THAT(RunHloPass(&conv_rewriter, module.get()), IsOkAndHolds(false));
    ASSERT_THAT(RunHloPass(&legalization, module.get()), IsOk());
    FakeHipDnn hipdnn(
        [](const se::gpu::HipDnnGraphSpec&, const se::gpu::HipDnnPlanRequest&)
            -> absl::StatusOr<se::gpu::HipDnnPlanInfo> {
          return absl::UnimplementedError("no engine accepts the graph");
        });
    ASSERT_THAT(Fuse(module.get(), &hipdnn), IsOkAndHolds(true));

    const HloInstruction* expected =
        FindOpcode(reference.get(), HloOpcode::kCustomCall);
    const HloInstruction* actual =
        FindOpcode(module.get(), HloOpcode::kCustomCall);
    ASSERT_NE(expected, nullptr);
    ASSERT_NE(actual, nullptr);
    EXPECT_EQ(actual->custom_call_target(), expected->custom_call_target());
    EXPECT_EQ(actual->shape(), expected->shape());
    ASSERT_EQ(actual->operand_count(), expected->operand_count());
    for (int i = 0; i < actual->operand_count(); ++i) {
      EXPECT_EQ(actual->operand(i)->shape(), expected->operand(i)->shape());
    }
    EXPECT_THAT(actual->window(), EqualsProto(expected->window()));
    EXPECT_THAT(actual->convolution_dimension_numbers(),
                EqualsProto(expected->convolution_dimension_numbers()));
    EXPECT_EQ(actual->feature_group_count(), expected->feature_group_count());
    EXPECT_EQ(actual->batch_group_count(), expected->batch_group_count());
    ASSERT_OK_AND_ASSIGN(const GpuBackendConfig actual_config,
                         actual->backend_config<GpuBackendConfig>());
    ASSERT_OK_AND_ASSIGN(const GpuBackendConfig expected_config,
                         expected->backend_config<GpuBackendConfig>());
    EXPECT_THAT(actual_config, EqualsProto(expected_config));
  }
}

// ---------------------------------------------------------------------------
// How a fusion is described to hipDNN.

class HipDnnConvFusionSpecTest : public HipDnnConvFusionTest {
 protected:
  // Fuses the convolution of `hlo` and returns the description of the fusion.
  absl::StatusOr<se::gpu::HipDnnGraphSpec> Spec(absl::string_view hlo) {
    ABSL_ASSIGN_OR_RETURN(module_, ParseAndReturnVerifiedModule(hlo));
    ConvFusionRewriter rewriter(device_);
    ABSL_RETURN_IF_ERROR(RunHloPass(&rewriter, module_.get()).status());
    const std::vector<HloFusionInstruction*> fusions =
        DnnFusions(module_.get());
    if (fusions.size() != 1) {
      return absl::InternalError("Expected one fusion.");
    }
    return HipDnnConvFusionSpec(*fusions[0]);
  }

  std::unique_ptr<HloModule> module_;
};

TEST_F(HipDnnConvFusionSpecTest, ForwardConvolution) {
  // Operands 0 and 1 are the operands of the fusion, operand 2 its result.
  // Channels-first tensors are packed in the order of their dimensions.
  EXPECT_THAT(Spec(kForward), IsOkAndHolds(EqualsProto(R"pb(
                name: "conv_fprop"
                io_data_type: kFloat
                tensors {
                  kind: OPERAND
                  name: "x"
                  dims: [ 2, 3, 8, 8 ]
                  strides: [ 192, 64, 8, 1 ]
                  operand_index: 0
                }
                tensors {
                  kind: OPERAND
                  name: "w"
                  dims: [ 4, 3, 3, 3 ]
                  strides: [ 27, 9, 3, 1 ]
                  operand_index: 1
                }
                tensors {
                  kind: OPERAND
                  name: "y"
                  dims: [ 2, 4, 8, 8 ]
                  strides: [ 256, 64, 8, 1 ]
                  operand_index: 2
                }
                nodes {
                  name: "conv"
                  conv {
                    kind: FPROP
                    lhs: 0
                    rhs: 1
                    result: 2
                    pre_padding: [ 1, 1 ]
                    post_padding: [ 1, 1 ]
                    stride: [ 1, 1 ]
                    dilation: [ 1, 1 ]
                  }
                }
              )pb")));
}

TEST_F(HipDnnConvFusionSpecTest, ChannelsLastIsDescribedThroughStrides) {
  // hipDNN takes the dimensions as [N, C, spatial...] whatever the layout;
  // the strides say that the channels are innermost.
  constexpr absl::string_view kHlo = R"(
    ENTRY e {
      x = f32[2,8,8,3] parameter(0)
      w = f32[4,3,3,3] parameter(1)
      ROOT conv = f32[2,3,3,4] convolution(x, w),
        window={size=3x3 stride=2x2 pad=1_1x1_1 rhs_dilate=2x2},
        dim_labels=b01f_o01i->b01f, convolution_kind=fprop
    })";
  ASSERT_OK_AND_ASSIGN(const se::gpu::HipDnnGraphSpec spec, Spec(kHlo));
  EXPECT_THAT(spec.tensors(0).dims(), ElementsAre(2, 3, 8, 8));
  EXPECT_THAT(spec.tensors(0).strides(), ElementsAre(192, 1, 24, 3));
  EXPECT_THAT(spec.tensors(1).dims(), ElementsAre(4, 3, 3, 3));
  EXPECT_THAT(spec.tensors(1).strides(), ElementsAre(27, 1, 9, 3));
  EXPECT_THAT(spec.tensors(2).dims(), ElementsAre(2, 4, 3, 3));
  EXPECT_THAT(spec.tensors(2).strides(), ElementsAre(36, 1, 12, 4));
  EXPECT_THAT(spec.nodes(0).conv().stride(), ElementsAre(2, 2));
  EXPECT_THAT(spec.nodes(0).conv().dilation(), ElementsAre(2, 2));
}

TEST_F(HipDnnConvFusionSpecTest, Gradients) {
  ASSERT_OK_AND_ASSIGN(const se::gpu::HipDnnGraphSpec dgrad,
                       Spec(kInputGradient));
  EXPECT_EQ(dgrad.name(), "conv_dgrad");
  EXPECT_EQ(dgrad.nodes(0).conv().kind(), se::gpu::HipDnnConvSpec::DGRAD);
  EXPECT_EQ(dgrad.tensors(0).name(), "dy");
  EXPECT_THAT(dgrad.tensors(0).dims(), ElementsAre(2, 4, 8, 8));
  EXPECT_EQ(dgrad.tensors(1).name(), "w");
  EXPECT_THAT(dgrad.tensors(1).dims(), ElementsAre(4, 3, 3, 3));
  EXPECT_EQ(dgrad.tensors(2).name(), "dx");
  EXPECT_THAT(dgrad.tensors(2).dims(), ElementsAre(2, 3, 8, 8));
  // The window of the convolution whose gradient this is.
  EXPECT_THAT(dgrad.nodes(0).conv().pre_padding(), ElementsAre(1, 1));
  EXPECT_THAT(dgrad.nodes(0).conv().post_padding(), ElementsAre(1, 1));
  EXPECT_THAT(dgrad.nodes(0).conv().stride(), ElementsAre(1, 1));

  // XLA has the input first and the output gradient second; the description
  // keeps that order.
  ASSERT_OK_AND_ASSIGN(const se::gpu::HipDnnGraphSpec wgrad,
                       Spec(kFilterGradient));
  EXPECT_EQ(wgrad.name(), "conv_wgrad");
  EXPECT_EQ(wgrad.nodes(0).conv().kind(), se::gpu::HipDnnConvSpec::WGRAD);
  EXPECT_EQ(wgrad.tensors(0).name(), "x");
  EXPECT_THAT(wgrad.tensors(0).dims(), ElementsAre(2, 3, 8, 8));
  EXPECT_EQ(wgrad.tensors(1).name(), "dy");
  EXPECT_THAT(wgrad.tensors(1).dims(), ElementsAre(2, 4, 8, 8));
  EXPECT_EQ(wgrad.tensors(2).name(), "dw");
  EXPECT_THAT(wgrad.tensors(2).dims(), ElementsAre(4, 3, 3, 3));
  EXPECT_THAT(wgrad.nodes(0).conv().pre_padding(), ElementsAre(1, 1));
  EXPECT_THAT(wgrad.nodes(0).conv().post_padding(), ElementsAre(1, 1));
}

TEST_F(HipDnnConvFusionSpecTest, OneSpatialDimensionIsAGraphOfRankThree) {
  // [N, C, W], without the dummy dimension a cuDNN graph needs.
  constexpr absl::string_view kHlo = R"(
    ENTRY e {
      x = f16[2,3,16] parameter(0)
      w = f16[4,3,5] parameter(1)
      ROOT conv = f16[2,4,8] convolution(x, w),
        window={size=5 stride=2 pad=2_2}, dim_labels=bf0_oi0->bf0,
        convolution_kind=fprop
    })";
  ASSERT_OK_AND_ASSIGN(const se::gpu::HipDnnGraphSpec spec, Spec(kHlo));
  EXPECT_EQ(spec.io_data_type(), se::dnn::DataType::kHalf);
  EXPECT_THAT(spec.tensors(0).dims(), ElementsAre(2, 3, 16));
  EXPECT_THAT(spec.tensors(0).strides(), ElementsAre(48, 16, 1));
  EXPECT_THAT(spec.tensors(1).dims(), ElementsAre(4, 3, 5));
  EXPECT_THAT(spec.tensors(1).strides(), ElementsAre(15, 5, 1));
  EXPECT_THAT(spec.tensors(2).dims(), ElementsAre(2, 4, 8));
  EXPECT_THAT(spec.tensors(2).strides(), ElementsAre(32, 8, 1));
  EXPECT_THAT(spec.nodes(0).conv().pre_padding(), ElementsAre(2));
  EXPECT_THAT(spec.nodes(0).conv().post_padding(), ElementsAre(2));
  EXPECT_THAT(spec.nodes(0).conv().stride(), ElementsAre(2));
  EXPECT_THAT(spec.nodes(0).conv().dilation(), ElementsAre(1));
}

TEST_F(HipDnnConvFusionSpecTest, OneSpatialDimensionChannelsLastAndGradient) {
  // The gradient of a channels-last convolution with respect to its filter,
  // with a bias on the way: the strides say where the channels are.
  constexpr absl::string_view kFilterGradientHlo = R"(
    ENTRY e {
      x = f32[2,16,3] parameter(0)
      dy = f32[2,16,4] parameter(1)
      ROOT dw = f32[4,5,3] convolution(x, dy), window={size=16 pad=2_2},
        dim_labels=f0b_i0o->f0b, convolution_kind=wgrad
    })";
  ASSERT_OK_AND_ASSIGN(const se::gpu::HipDnnGraphSpec wgrad,
                       Spec(kFilterGradientHlo));
  EXPECT_EQ(wgrad.name(), "conv_wgrad");
  EXPECT_THAT(wgrad.tensors(0).dims(), ElementsAre(2, 3, 16));
  EXPECT_THAT(wgrad.tensors(0).strides(), ElementsAre(48, 1, 3));
  EXPECT_THAT(wgrad.tensors(1).dims(), ElementsAre(2, 4, 16));
  EXPECT_THAT(wgrad.tensors(1).strides(), ElementsAre(64, 1, 4));
  EXPECT_THAT(wgrad.tensors(2).dims(), ElementsAre(4, 3, 5));
  EXPECT_THAT(wgrad.tensors(2).strides(), ElementsAre(15, 1, 3));
  EXPECT_THAT(wgrad.nodes(0).conv().pre_padding(), ElementsAre(2));
  EXPECT_THAT(wgrad.nodes(0).conv().post_padding(), ElementsAre(2));
  EXPECT_THAT(wgrad.nodes(0).conv().stride(), ElementsAre(1));

  constexpr absl::string_view kBiasHlo = R"(
    ENTRY e {
      x = f32[2,16,3] parameter(0)
      w = f32[4,5,3] parameter(1)
      b = f32[4] parameter(2)
      conv = f32[2,16,4] convolution(x, w), window={size=5 pad=2_2},
        dim_labels=b0f_o0i->b0f, convolution_kind=fprop
      bb = f32[2,16,4] broadcast(b), dimensions={2}
      sum = f32[2,16,4] add(conv, bb)
      zero = f32[] constant(0)
      zeros = f32[2,16,4] broadcast(zero), dimensions={}
      ROOT relu = f32[2,16,4] maximum(sum, zeros)
    })";
  ASSERT_OK_AND_ASSIGN(const se::gpu::HipDnnGraphSpec fused, Spec(kBiasHlo));
  EXPECT_EQ(fused.name(), "conv_fprop_bias_relu");
  // [1, K, 1], packed with the channels innermost.
  const se::gpu::HipDnnTensorSpec& bias = fused.tensors(3);
  EXPECT_EQ(bias.name(), "bias");
  EXPECT_THAT(bias.dims(), ElementsAre(1, 4, 1));
  EXPECT_THAT(bias.strides(), ElementsAre(4, 1, 4));
}

TEST_F(HipDnnConvFusionSpecTest, WithoutItsEpilogueAFusionIsItsConvolution) {
  // What hipDNN is asked about when the epilogue of a fusion may be left to
  // XLA: the graph of the fusion the rewriter builds for the convolution
  // alone.
  ASSERT_OK_AND_ASSIGN(const se::gpu::HipDnnGraphSpec conv_alone,
                       Spec(kForward));
  ASSERT_OK_AND_ASSIGN(const se::gpu::HipDnnGraphSpec fused,
                       Spec(WithType(kForwardBiasRelu, "f32")));
  EXPECT_EQ(fused.nodes_size(), 3);
  const std::vector<HloFusionInstruction*> fusions = DnnFusions(module_.get());
  ASSERT_THAT(fusions, SizeIs(1));
  EXPECT_THAT(HipDnnConvFusionSpec(*fusions[0], /*with_epilogue=*/false),
              IsOkAndHolds(EqualsProto(conv_alone)));
  // A fusion without an epilogue is the same graph either way.
  ASSERT_OK_AND_ASSIGN(const se::gpu::HipDnnGraphSpec again, Spec(kForward));
  EXPECT_THAT(HipDnnConvFusionSpec(*DnnFusions(module_.get())[0],
                                   /*with_epilogue=*/false),
              IsOkAndHolds(EqualsProto(again)));
}

TEST_F(HipDnnConvFusionSpecTest, BiasAndRectifier) {
  // The values inside the graph are f32 whatever the operands are; the bias
  // is added in the type of the operands, as hipDNN's engines want it.
  EXPECT_THAT(
      Spec(WithType(kForwardBiasRelu, "f16")), IsOkAndHolds(EqualsProto(R"pb(
        name: "conv_fprop_bias_relu"
        io_data_type: kHalf
        tensors {
          kind: OPERAND
          name: "x"
          data_type: kHalf
          dims: [ 2, 3, 8, 8 ]
          strides: [ 192, 64, 8, 1 ]
          operand_index: 0
        }
        tensors {
          kind: OPERAND
          name: "w"
          data_type: kHalf
          dims: [ 4, 3, 3, 3 ]
          strides: [ 27, 9, 3, 1 ]
          operand_index: 1
        }
        tensors {
          kind: VIRTUAL
          name: "conv"
          dims: [ 2, 4, 8, 8 ]
          strides: [ 256, 64, 8, 1 ]
        }
        tensors {
          kind: OPERAND
          name: "bias"
          data_type: kHalf
          dims: [ 1, 4, 1, 1 ]
          strides: [ 4, 1, 1, 1 ]
          operand_index: 2
        }
        tensors {
          kind: VIRTUAL
          name: "sum"
          dims: [ 2, 4, 8, 8 ]
          strides: [ 256, 64, 8, 1 ]
        }
        tensors {
          kind: OPERAND
          name: "y"
          data_type: kHalf
          dims: [ 2, 4, 8, 8 ]
          strides: [ 256, 64, 8, 1 ]
          operand_index: 3
        }
        nodes {
          name: "conv"
          conv {
            kind: FPROP
            lhs: 0
            rhs: 1
            result: 2
            pre_padding: [ 1, 1 ]
            post_padding: [ 1, 1 ]
            stride: [ 1, 1 ]
            dilation: [ 1, 1 ]
          }
        }
        nodes {
          name: "bias"
          pointwise { mode: ADD in0: 2 in1: 3 result: 4 compute_type: kHalf }
        }
        nodes {
          name: "relu"
          pointwise { mode: RELU in0: 4 result: 5 }
        }
      )pb")));
}

TEST_F(HipDnnConvFusionSpecTest, ChannelsLastBiasAndClips) {
  constexpr absl::string_view kHlo = R"(
    ENTRY e {
      x = f32[2,8,8,3] parameter(0)
      w = f32[4,3,3,3] parameter(1)
      b = f32[4] parameter(2)
      conv = f32[2,8,8,4] convolution(x, w), window={size=3x3 pad=1_1x1_1},
        dim_labels=b01f_o01i->b01f, convolution_kind=fprop
      bb = f32[2,8,8,4] broadcast(b), dimensions={3}
      sum = f32[2,8,8,4] add(conv, bb)
      lo = f32[] constant(-0.5)
      hi = f32[] constant(2)
      ROOT clamp = f32[2,8,8,4] clamp(lo, sum, hi)
    })";
  ASSERT_OK_AND_ASSIGN(const se::gpu::HipDnnGraphSpec spec, Spec(kHlo));
  // [1, K, 1, 1], packed with the channels innermost.
  const se::gpu::HipDnnTensorSpec& bias = spec.tensors(3);
  EXPECT_EQ(bias.name(), "bias");
  EXPECT_THAT(bias.dims(), ElementsAre(1, 4, 1, 1));
  EXPECT_THAT(bias.strides(), ElementsAre(4, 1, 4, 4));
  const se::gpu::HipDnnPointwiseSpec& relu = spec.nodes(2).pointwise();
  EXPECT_EQ(relu.mode(), se::gpu::HipDnnPointwiseSpec::RELU);
  EXPECT_EQ(relu.relu_lower_clip(), -0.5f);
  EXPECT_EQ(relu.relu_upper_clip(), 2.f);
}

TEST_F(HipDnnConvFusionSpecTest, RejectsWhatHipDnnHasNoGraphFor) {
  // The window of a convolution nothing legalized.
  constexpr absl::string_view kBaseDilation = R"(
    ENTRY e {
      x = f32[2,3,8,8] parameter(0)
      w = f32[4,3,3,3] parameter(1)
      ROOT conv = f32[2,4,15,15] convolution(x, w),
        window={size=3x3 pad=1_1x1_1 lhs_dilate=2x2},
        dim_labels=bf01_oi01->bf01, convolution_kind=fprop
    })";
  EXPECT_THAT(Spec(kBaseDilation),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("without base dilation")));

  // A fusion that computes more than hipDNN's epilogue. ConvFusionRewriter
  // does not build one for ROCm; one built elsewhere is turned down.
  constexpr absl::string_view kOtherFusion = R"(
    fused {
      x = f32[2,3,8,8] parameter(0)
      w = f32[4,3,3,3] parameter(1)
      conv = f32[2,4,8,8] convolution(x, w), window={size=3x3 pad=1_1x1_1},
        dim_labels=bf01_oi01->bf01, convolution_kind=fprop
      ROOT tanh = f32[2,4,8,8] tanh(conv)
    }

    ENTRY e {
      x = f32[2,3,8,8] parameter(0)
      w = f32[4,3,3,3] parameter(1)
      ROOT fusion = f32[2,4,8,8] fusion(x, w), kind=kCustom, calls=fused,
        backend_config={"fusion_backend_config":{"kind":"__cudnn$fusion"}}
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kOtherFusion));
  EXPECT_THAT(HipDnnConvFusionSpec(*Cast<HloFusionInstruction>(
                  module->entry_computation()->root_instruction())),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("after its convolution")));
}

// ---------------------------------------------------------------------------
// The fusion compiler.

class HipDnnFusionCompilerTest : public HipDnnConvFusionTest {
 protected:
  // Fuses the convolutions of `hlo` with `hipdnn`'s consent and compiles the
  // fusions.
  absl::Status FuseAndCompile(absl::string_view hlo, FakeHipDnn* hipdnn,
                              CompiledCudnnGraphCache* cache = nullptr) {
    ABSL_ASSIGN_OR_RETURN(module_, ParseAndReturnVerifiedModule(hlo));
    ABSL_RETURN_IF_ERROR(Fuse(module_.get(), hipdnn).status());
    HipDnnFusionCompiler compiler(hipdnn, device_, compiled_graphs_, cache);
    return RunHloPass(&compiler, module_.get()).status();
  }

  std::unique_ptr<HloModule> module_;
  BinaryMap compiled_graphs_;
};

TEST_F(HipDnnFusionCompilerTest, StoresTheGraphAndReservesItsWorkspace) {
  FakeHipDnn hipdnn(/*workspace_size=*/4096);
  ASSERT_THAT(FuseAndCompile(kForward, &hipdnn), IsOk());

  const std::vector<HloFusionInstruction*> fusions = DnnFusions(module_.get());
  ASSERT_THAT(fusions, SizeIs(1));
  // The fusion returns its result and the workspace.
  const HloInstruction* root = fusions[0]->fused_expression_root();
  ASSERT_TRUE(IsWorkspaceAllocationRoot(*root));
  EXPECT_EQ(ShapeUtil::ByteSizeOf(root->operand(1)->shape()), 4096);
  EXPECT_EQ(module_->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kGetTupleElement);

  // The graph is stored under the fingerprint of the computation the thunk
  // is emitted for, pinned to the engine the fusion was accepted with.
  ASSERT_THAT(compiled_graphs_, SizeIs(1));
  const std::string fingerprint = emitters::GetComputationFingerprint(
      fusions[0]->fused_instructions_computation(), {});
  ASSERT_TRUE(compiled_graphs_.contains(fingerprint));
  ASSERT_OK_AND_ASSIGN(
      const se::gpu::HipDnnCompiledGraph compiled,
      se::gpu::ParseHipDnnCompiledGraph(compiled_graphs_.at(fingerprint)));
  EXPECT_EQ(compiled.engine_id(), FakeHipDnn::kEngineId);
  EXPECT_EQ(compiled.workspace_size(), 4096);
  EXPECT_EQ(compiled.spec().name(), "conv_fprop");
  ASSERT_THAT(hipdnn.compile_requests, SizeIs(1));
  EXPECT_EQ(hipdnn.compile_requests[0].engine_id, FakeHipDnn::kEngineId);
}

TEST_F(HipDnnFusionCompilerTest, NoWorkspaceNoTuple) {
  FakeHipDnn hipdnn(/*workspace_size=*/0);
  ASSERT_THAT(FuseAndCompile(kForward, &hipdnn), IsOk());
  const std::vector<HloFusionInstruction*> fusions = DnnFusions(module_.get());
  ASSERT_THAT(fusions, SizeIs(1));
  EXPECT_EQ(fusions[0]->fused_expression_root()->opcode(),
            HloOpcode::kConvolution);
  EXPECT_THAT(compiled_graphs_, SizeIs(1));
}

TEST_F(HipDnnFusionCompilerTest, IdenticalFusionsShareOneGraph) {
  constexpr absl::string_view kHlo = R"(
    ENTRY e {
      x = f32[2,4,8,8] parameter(0)
      w = f32[4,4,3,3] parameter(1)
      first = f32[2,4,8,8] convolution(x, w), window={size=3x3 pad=1_1x1_1},
        dim_labels=bf01_oi01->bf01, convolution_kind=fprop
      ROOT second = f32[2,4,8,8] convolution(first, w),
        window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_oi01->bf01,
        convolution_kind=fprop
    })";
  FakeHipDnn hipdnn(/*workspace_size=*/128);
  ASSERT_THAT(FuseAndCompile(kHlo, &hipdnn), IsOk());
  EXPECT_THAT(DnnFusions(module_.get()), SizeIs(2));
  for (const HloFusionInstruction* fusion : DnnFusions(module_.get())) {
    EXPECT_TRUE(IsWorkspaceAllocationRoot(*fusion->fused_expression_root()));
  }
  EXPECT_THAT(hipdnn.compiled, SizeIs(1));
  EXPECT_THAT(compiled_graphs_, SizeIs(1));
}

TEST_F(HipDnnFusionCompilerTest, CacheIsKeyedByTheHipDnnStack) {
  CompiledCudnnGraphCache cache;
  FakeHipDnn hipdnn(/*workspace_size=*/128);
  ASSERT_THAT(FuseAndCompile(kForward, &hipdnn, &cache), IsOk());
  EXPECT_THAT(hipdnn.compiled, SizeIs(1));
  EXPECT_EQ(cache.size(), 1);

  // The same module again: the graph comes from the cache.
  compiled_graphs_.clear();
  ASSERT_THAT(FuseAndCompile(kForward, &hipdnn, &cache), IsOk());
  EXPECT_THAT(hipdnn.compiled, SizeIs(1));
  EXPECT_THAT(compiled_graphs_, SizeIs(1));
  EXPECT_TRUE(IsWorkspaceAllocationRoot(
      *DnnFusions(module_.get())[0]->fused_expression_root()));

  // Another hipDNN, with other engine plugins, must not be handed graphs that
  // were built with this one.
  hipdnn.info.engine_plugins = {"libother_plugin.so"};
  ASSERT_THAT(FuseAndCompile(kForward, &hipdnn, &cache), IsOk());
  EXPECT_THAT(hipdnn.compiled, SizeIs(2));
  EXPECT_EQ(cache.size(), 2);
}

TEST_F(HipDnnFusionCompilerTest, RecompilingAFusionKeepsItsWorkspace) {
  FakeHipDnn hipdnn(/*workspace_size=*/4096);
  ASSERT_THAT(FuseAndCompile(kForward, &hipdnn), IsOk());
  const std::string hlo_with_workspace = module_->ToString();

  // The optimized module again, in a compilation that has no graphs yet.
  compiled_graphs_.clear();
  HipDnnFusionCompiler compiler(&hipdnn, device_, compiled_graphs_);
  ASSERT_THAT(RunHloPass(&compiler, module_.get()), IsOk());
  EXPECT_THAT(compiled_graphs_, SizeIs(1));
  EXPECT_EQ(module_->ToString(), hlo_with_workspace);

  // A plan that needs more than the fusion reserves cannot be used.
  compiled_graphs_.clear();
  FakeHipDnn greedy(/*workspace_size=*/8192);
  HipDnnFusionCompiler greedy_compiler(&greedy, device_, compiled_graphs_);
  EXPECT_THAT(RunHloPass(&greedy_compiler, module_.get()),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("needs a workspace of 8192 bytes")));
}

TEST_F(HipDnnFusionCompilerTest, ReportsWhyHipDnnCannotCompileAFusion) {
  FakeHipDnn hipdnn;
  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(kForward));
  ASSERT_THAT(Fuse(module_.get(), &hipdnn), IsOkAndHolds(true));

  HipDnnFusionCompiler compiler(
      absl::FailedPreconditionError("hipDNN is disabled. Enable it with "
                                    "XLA_FLAGS=--xla_gpu_enable_hipdnn=true."),
      device_, compiled_graphs_);
  EXPECT_THAT(RunHloPass(&compiler, module_.get()),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       AllOf(HasSubstr("--xla_gpu_enable_hipdnn=true"),
                             HasSubstr("only hipDNN can run"))));
}

TEST_F(HipDnnFusionCompilerTest, ModulesWithoutFusionsDoNotNeedHipDnn) {
  constexpr absl::string_view kHlo = R"(
    ENTRY e {
      x = f32[4] parameter(0)
      ROOT y = f32[4] negate(x)
    })";
  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(kHlo));
  HipDnnFusionCompiler compiler(
      absl::FailedPreconditionError("hipDNN is disabled."), device_,
      compiled_graphs_);
  EXPECT_THAT(RunHloPass(&compiler, module_.get()), IsOkAndHolds(false));
  EXPECT_THAT(compiled_graphs_, IsEmpty());
}

// ---------------------------------------------------------------------------
// Fusions a module arrives with. The modules are the ones the cuDNN fusion
// tests run on CUDA.

using HipDnnFusionPlannerTest = HipDnnConvFusionTest;

std::optional<int64_t> PlanId(const HloInstruction& fusion) {
  const GpuBackendConfig config =
      fusion.backend_config<GpuBackendConfig>().value();
  const CuDnnFusionConfig& fusion_config =
      config.fusion_backend_config().cudnn_fusion_config();
  if (!fusion_config.has_plan_id()) {
    return std::nullopt;
  }
  return fusion_config.plan_id();
}

TEST_F(HipDnnFusionPlannerTest, GivesFusionsWithoutAPlanTheirEngine) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kConvFpropReluNhwcFusionHlo));
  ASSERT_THAT(DnnFusions(module.get()), SizeIs(1));
  ASSERT_EQ(PlanId(*DnnFusions(module.get())[0]), std::nullopt);

  FakeHipDnn hipdnn;
  HipDnnFusionPlanner planner(&hipdnn, /*require_determinism=*/false);
  EXPECT_THAT(RunHloPass(&planner, module.get()), IsOkAndHolds(true));
  EXPECT_EQ(PlanId(*DnnFusions(module.get())[0]), FakeHipDnn::kEngineId);
  // hipDNN was asked about the convolution and its rectifier.
  ASSERT_THAT(hipdnn.probed, SizeIs(1));
  EXPECT_EQ(hipdnn.probed[0].name(), "conv_fprop_relu");
  EXPECT_FALSE(hipdnn.probe_requests[0].require_determinism);

  // Once a fusion has its engine there is nothing left to ask.
  EXPECT_THAT(RunHloPass(&planner, module.get()), IsOkAndHolds(false));
  EXPECT_THAT(hipdnn.probed, SizeIs(1));
}

TEST_F(HipDnnFusionPlannerTest, DeterminismIsPartOfTheQuestion) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kConvFpropReluNhwcFusionHlo));
  FakeHipDnn hipdnn;
  HipDnnFusionPlanner planner(&hipdnn, /*require_determinism=*/true);
  EXPECT_THAT(RunHloPass(&planner, module.get()), IsOkAndHolds(true));
  EXPECT_EQ(PlanId(*DnnFusions(module.get())[0]),
            FakeHipDnn::kDeterministicEngineId);
  EXPECT_TRUE(hipdnn.probe_requests[0].require_determinism);
  EXPECT_FALSE(hipdnn.probe_requests[0].measure);
}

TEST_F(HipDnnFusionPlannerTest, MeasuresTheEnginesWhereTheCompilerAutotunes) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kConvFpropReluNhwcFusionHlo));
  FakeHipDnn hipdnn;
  se::gpu::HipDnnMeasurementCache cache;
  cache.directory = "/kept";
  HipDnnFusionPlanner planner(&hipdnn, /*require_determinism=*/false,
                              /*measure=*/true, /*allocator=*/nullptr, cache);
  EXPECT_THAT(RunHloPass(&planner, module.get()), IsOkAndHolds(true));
  EXPECT_EQ(PlanId(*DnnFusions(module.get())[0]), FakeHipDnn::kEngineId);
  ASSERT_THAT(hipdnn.probe_requests, SizeIs(1));
  EXPECT_TRUE(hipdnn.probe_requests[0].measure);
  // With the place the compiler keeps measurements in.
  EXPECT_EQ(hipdnn.probe_requests[0].cache.directory, "/kept");
  // What such a fusion computes is not the planner's to change: there is
  // nothing to compare the fusion with.
  EXPECT_THAT(hipdnn.copies_measured, IsEmpty());
}

TEST_F(HipDnnFusionPlannerTest, LeavesFusionsOfTheRewriterAlone) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kForward));
  FakeHipDnn hipdnn;
  ASSERT_THAT(Fuse(module.get(), &hipdnn), IsOkAndHolds(true));
  ASSERT_THAT(hipdnn.probed, SizeIs(1));

  // Not even a hipDNN that cannot be used matters to them here.
  HipDnnFusionPlanner planner(
      absl::FailedPreconditionError("hipDNN is disabled."),
      /*require_determinism=*/false);
  EXPECT_THAT(RunHloPass(&planner, module.get()), IsOkAndHolds(false));
}

TEST_F(HipDnnFusionPlannerTest, ModulesWithoutFusionsDoNotNeedHipDnn) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kForward));
  HipDnnFusionPlanner planner(
      absl::FailedPreconditionError("hipDNN is disabled."),
      /*require_determinism=*/false);
  EXPECT_THAT(RunHloPass(&planner, module.get()), IsOkAndHolds(false));
}

TEST_F(HipDnnFusionPlannerTest, ReportsWhatHipDnnHasNoGraphFor) {
  // hipDNN fuses a rectifier with forward convolutions only. Being disabled is
  // beside the point for such a fusion, so that is not what the error says.
  for (absl::string_view hlo :
       {kConvWgradReluNhwcFusionHlo, kConvDgradReluNhwcFusionHlo}) {
    SCOPED_TRACE(hlo);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(hlo));
    HipDnnFusionPlanner planner(
        absl::FailedPreconditionError("hipDNN is disabled."),
        /*require_determinism=*/false);
    EXPECT_THAT(
        RunHloPass(&planner, module.get()),
        StatusIs(absl::StatusCode::kUnimplemented,
                 AllOf(HasSubstr("is a DNN-library graph fusion"),
                       HasSubstr("hipDNN has no graph for what it computes"),
                       HasSubstr("convolution_kind="))));
  }
}

TEST_F(HipDnnFusionPlannerTest, ReportsWhyHipDnnCannotBeUsed) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kConvFpropReluNhwcFusionHlo));
  HipDnnFusionPlanner planner(
      absl::FailedPreconditionError("hipDNN is disabled. Enable it with "
                                    "XLA_FLAGS=--xla_gpu_enable_hipdnn=true."),
      /*require_determinism=*/false);
  EXPECT_THAT(RunHloPass(&planner, module.get()),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       AllOf(HasSubstr("hipDNN cannot be used"),
                             HasSubstr("--xla_gpu_enable_hipdnn=true"))));
  EXPECT_EQ(PlanId(*DnnFusions(module.get())[0]), std::nullopt);
}

TEST_F(HipDnnFusionPlannerTest, ReportsFusionsWithoutAnExecutionPlan) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kConvFpropReluNhwcFusionHlo));
  FakeHipDnn hipdnn(
      [](const se::gpu::HipDnnGraphSpec&, const se::gpu::HipDnnPlanRequest&)
          -> absl::StatusOr<se::gpu::HipDnnPlanInfo> {
        return absl::UnimplementedError("no engine accepts the graph");
      });
  HipDnnFusionPlanner planner(&hipdnn, /*require_determinism=*/false);
  EXPECT_THAT(RunHloPass(&planner, module.get()),
              StatusIs(absl::StatusCode::kUnimplemented,
                       AllOf(HasSubstr("hipDNN has no execution plan for it"),
                             HasSubstr("no engine accepts the graph"))));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
