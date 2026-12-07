/* Copyright 2020 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/transforms/conv_padding_legalization.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/hlo/transforms/conv_kind_assignment.h"
#include "xla/backends/gpu/hlo/transforms/conv_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/cudnn_fused_conv_rewriter.h"
#include "xla/backends/gpu/hlo/utils/conv_utils.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/hlo/testlib/test.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/tests/literal_test_util.h"
#include "xla/window_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

namespace m = ::xla::match;

using ConvPaddingLegalizationTest = HloHardwareIndependentTestBase;

TEST_F(ConvPaddingLegalizationTest, BackwardInputConvolve) {
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule convolution_module
ENTRY %convolution (operand f64[2,2,2,3]{3,2,1,0}) -> (f64[2,2,4,4]{3,2,1,0}, u8[0]) {
  %operand = f64[2,2,2,3]{3,2,1,0} parameter(0)
  %kernel = f64[2,3,2,3]{3,2,1,0} constant(
  {
    { /*i0=0*/
    { /*i1=0*/
      { 0.29629629629629628, 0.30246913580246915, 0.30864197530864196 },
      { 0.31481481481481483, 0.32098765432098764, 0.3271604938271605 }
    },
    { /*i1=1*/
      { 0.25925925925925924, 0.26543209876543211, 0.27160493827160492 },
      { 0.27777777777777779, 0.2839506172839506, 0.29012345679012347 }
    },
    { /*i1=2*/
      { 0.22222222222222221, 0.22839506172839505, 0.23456790123456789 },
      { 0.24074074074074073, 0.24691358024691357, 0.25308641975308643 }
    }
    },
    { /*i0=1*/
    { /*i1=0*/
      { 0.18518518518518517, 0.19135802469135801, 0.19753086419753085 },
      { 0.20370370370370369, 0.20987654320987653, 0.21604938271604937 }
    },
    { /*i1=1*/
      { 0.14814814814814814, 0.15432098765432098, 0.16049382716049382 },
      { 0.16666666666666666, 0.1728395061728395, 0.17901234567901234 }
    },
    { /*i2=2*/
      { 0.1111111111111111, 0.11728395061728394, 0.12345679012345678 },
      { 0.12962962962962962, 0.13580246913580246, 0.1419753086419753 }
    }
    }
  })
  %reverse = f64[2,3,2,3]{3,2,1,0} reverse(%kernel), dimensions={0,1}
  ROOT %custom-call = (f64[2,2,4,4]{3,2,1,0}, u8[0]{0}) custom-call(f64[2,2,2,3]{3,2,1,0} %operand, f64[2,3,2,3]{3,2,1,0} %reverse), window={size=2x3 stride=2x2 pad=0_0x0_1}, dim_labels=bf01_01io->b01f, custom_call_target="__cudnn$convBackwardInput", backend_config="{\"algorithm\":\"0\",\"tensor_ops_enabled\":false,\"conv_result_scale\":1,\"activation_mode\":\"0\",\"side_input_scale\":0}"
}
                                               )")
                    .value();
  ASSERT_TRUE(ConvPaddingLegalization().Run(module.get()).value());
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Tuple(
                        m::Slice(m::GetTupleElement(
                            m::CustomCall({kCudnnConvBackwardInputCallTarget},
                                          m::Op(), m::Reverse(m::Constant())),
                            0)),
                        m::GetTupleElement())));
  auto slice = root->operand(0);
  Shape expected_slice_shape = ShapeUtil::MakeShape(F64, {2, 2, 4, 4});
  EXPECT_TRUE(ShapeUtil::Equal(slice->shape(), expected_slice_shape));
  auto conv = slice->operand(0);
  Shape expected_conv_shape = ShapeUtil::MakeShape(F64, {2, 2, 4, 5});
  EXPECT_TRUE(ShapeUtil::Equal(conv->shape(), expected_conv_shape));
}

TEST_F(ConvPaddingLegalizationTest, ForwardConvolveWithWindowDilation) {
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule convolution_module
ENTRY %convolution (input f32[1,3,5,5]{3,2,1,0}, kernel f32[3,3,3,3]{3,2,1,0}) -> (f32[1,3,5,5]{3,2,1,0}, u8[0]) {
  %input = f32[1,3,5,5]{3,2,1,0} parameter(0)
  %kernel = f32[3,3,3,3]{3,2,1,0} parameter(1)
  ROOT %custom-call = (f32[1,3,5,5]{3,2,1,0}, u8[0]{0}) custom-call(%input, %kernel), window={size=3x3 pad=2_2x2_2 rhs_dilate=2x2}, dim_labels=bf01_01io->bf01, custom_call_target="__cudnn$convForward"
}
                                               )")
                    .value();
  EXPECT_FALSE(ConvPaddingLegalization().Run(module.get()).value());
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root,
              GmockMatch(m::CustomCall({kCudnnConvForwardCallTarget},
                                       m::Parameter(0), m::Parameter(1))));
  for (int i = 0; i < 2; ++i) {
    const WindowDimension& dim = root->window().dimensions(i);
    EXPECT_EQ(2, dim.window_dilation());
    EXPECT_EQ(3, dim.size());
  }
}

TEST_F(ConvPaddingLegalizationTest,
       ForwardConvolveWithWindowDilationAndAsymmetricPadding) {
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule convolution_module
ENTRY %convolution (input f32[1,3,5,5]{3,2,1,0}, kernel f32[3,3,3,3]{3,2,1,0}) -> (f32[1,3,5,5]{3,2,1,0}, u8[0]) {
  %input = f32[1,3,5,5]{3,2,1,0} parameter(0)
  %kernel = f32[3,3,3,3]{3,2,1,0} parameter(1)
  ROOT %custom-call = (f32[1,3,5,5]{3,2,1,0}, u8[0]{0}) custom-call(%input, %kernel), window={size=3x3 pad=1_2x1_2 rhs_dilate=2x2}, dim_labels=bf01_01io->bf01, custom_call_target="__cudnn$convForward"
}
                                               )")
                    .value();
  ASSERT_TRUE(ConvPaddingLegalization().Run(module.get()).value());
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root,
              GmockMatch(m::CustomCall({kCudnnConvForwardCallTarget},
                                       m::Pad(m::Parameter(0), m::Op()),
                                       m::Pad(m::Parameter(1), m::Op()))));
  for (int i = 0; i < 2; ++i) {
    const WindowDimension& dim = root->window().dimensions(i);
    EXPECT_EQ(1, dim.window_dilation());
  }
}

TEST_F(ConvPaddingLegalizationTest,
       ForwardConvolveWithWindowDilationAndBaseDilation) {
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule convolution_module
ENTRY %convolution (input f32[1,3,5,5]{3,2,1,0}, kernel f32[3,3,3,3]{3,2,1,0}) -> (f32[1,3,9,9]{3,2,1,0}, u8[0]) {
  %input = f32[1,3,5,5]{3,2,1,0} parameter(0)
  %kernel = f32[3,3,3,3]{3,2,1,0} parameter(1)
  ROOT %custom-call = (f32[1,3,9,9]{3,2,1,0}, u8[0]{0}) custom-call(%input, %kernel), window={size=3x3 pad=2_2x2_2 rhs_dilate=2x2 lhs_dilate=2x2}, dim_labels=bf01_01io->bf01, custom_call_target="__cudnn$convForward"
}
                                               )")
                    .value();
  ASSERT_TRUE(ConvPaddingLegalization().Run(module.get()).value());
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root,
              GmockMatch(m::CustomCall({kCudnnConvForwardCallTarget},
                                       m::Pad(m::Parameter(0), m::Op()),
                                       m::Pad(m::Parameter(1), m::Op()))));
  for (int i = 0; i < 2; ++i) {
    const WindowDimension& dim = root->window().dimensions(i);
    EXPECT_EQ(1, dim.window_dilation());
  }
}

TEST_F(ConvPaddingLegalizationTest,
       ForwardHloConvolveWithWindowDilationAndBaseDilation) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
  HloModule convolution_module
  ENTRY %convolution (input f32[1,3,5,5]{3,2,1,0}, kernel f32[3,3,3,3]{3,2,1,0}) -> f32[1,3,9,9]{3,2,1,0} {
    %input = f32[1,3,5,5]{3,2,1,0} parameter(0)
    %kernel = f32[3,3,3,3]{3,2,1,0} parameter(1)
    ROOT %conv = f32[1,3,9,9]{3,2,1,0} convolution(%input, %kernel), window={size=3x3 pad=2_2x2_2 rhs_dilate=2x2 lhs_dilate=2x2}, dim_labels=bf01_01io->bf01, convolution_kind=fprop
  }
                                                 )"));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       ConvPaddingLegalization().Run(module.get()));
  ASSERT_TRUE(changed);
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root,
              GmockMatch(m::Convolution(m::Pad(m::Parameter(0), m::Op()),
                                        m::Pad(m::Parameter(1), m::Op()))));
  for (int i = 0; i < 2; ++i) {
    const WindowDimension& dim = root->window().dimensions(i);
    EXPECT_EQ(1, dim.window_dilation());
  }
}

TEST_F(ConvPaddingLegalizationTest,
       BackwardFilterHloConvolveWithNegativePadding) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
  HloModule convolution_module
  ENTRY %convolution (input f16[2,2,3,4]{3,2,1,0}, gradients f16[2,3,2,4]{3,2,1,0}) -> f16[3,2,1,2]{3,2,1,0} {
    %input = f16[2,2,3,4]{3,2,1,0} parameter(0)
    %gradients = f16[2,3,2,4]{3,2,1,0} parameter(1)
    ROOT %conv = f16[3,2,1,2]{3,2,1,0} convolution(%input, %gradients), window={size=2x4 pad=1_-1x0_1 rhs_dilate=2x1}, dim_labels=fb01_io01->fb01, convolution_kind=wgrad
  }
                                                 )"));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       ConvPaddingLegalization().Run(module.get()));
  ASSERT_TRUE(changed);
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root,
              GmockMatch(m::Convolution(m::Slice(m::Pad()), m::Parameter(1))));
  EXPECT_TRUE(window_util::HasSymmetricPadding(root->window()));
  EXPECT_FALSE(window_util::HasNegativePadding(root->window()));
}

// hipDNN accepts a convolution only if its padding is symmetric and not
// negative, and it has no base dilation. The window it gets is the one
// RestoreWindow returns for a convolution with a kind. These tests run the
// passes that prepare convolutions for hipDNN, in the order of the ROCm
// compiler, and check that window for every kind of convolution.
struct HipDnnPaddingCase {
  std::string name;
  // A module with one convolution.
  std::string hlo;
  // The kind ConvKindAssignment gives the convolution.
  ConvolutionKind kind;
  // Whether ConvPaddingLegalization has to change the convolution.
  bool legalized;
};

class HipDnnConvPaddingTest
    : public HloHardwareIndependentTestBase,
      public ::testing::WithParamInterface<HipDnnPaddingCase> {
 protected:
  static se::GpuComputeCapability RocmComputeCapability() {
    return se::GpuComputeCapability{se::RocmComputeCapability{"gfx950"}};
  }

  absl::StatusOr<std::unique_ptr<VerifiedHloModule>> Parse(
      absl::string_view hlo) {
    HloModuleConfig config = GetModuleConfigForTest();
    config.mutable_debug_options().set_xla_gpu_enable_hipdnn(true);
    return ParseAndReturnVerifiedModule(hlo, config);
  }

  // Returns arguments for the entry computation of `module`: small integers,
  // so that every sum of products is exact.
  static std::vector<Literal> MakeArguments(const HloModule& module) {
    std::vector<Literal> arguments;
    for (const HloInstruction* parameter :
         module.entry_computation()->parameter_instructions()) {
      const int64_t seed = parameter->parameter_number();
      arguments.push_back(LiteralUtil::CreateLiteralWithGenerator<F32, float>(
                              parameter->shape(),
                              [seed](absl::Span<const int64_t> index) {
                                int64_t value = seed;
                                for (int64_t i : index) {
                                  value = value * 7 + i + 3;
                                }
                                return static_cast<float>(value % 5 - 2);
                              })
                              .value());
    }
    return arguments;
  }

  // Returns the size of the result of a convolution along one spatial
  // dimension.
  static int64_t OutputSize(int64_t input_size, int64_t filter_size,
                            const WindowDimension& dim) {
    const int64_t dilated_filter_size =
        (filter_size - 1) * dim.window_dilation() + 1;
    const int64_t padded_input_size =
        input_size + dim.padding_low() + dim.padding_high();
    return padded_input_size < dilated_filter_size
               ? 0
               : (padded_input_size - dilated_filter_size) / dim.stride() + 1;
  }

  // Checks the window that hipDNN gets for `conv`.
  static void ExpectLegalWindow(const HloConvolutionInstruction* conv) {
    SCOPED_TRACE(conv->ToString());
    const std::optional<Window> window = RestoreWindow(conv);
    ASSERT_TRUE(window.has_value());
    SCOPED_TRACE(window_util::ToString(*window));
    EXPECT_TRUE(window_util::HasSymmetricPadding(*window));
    EXPECT_FALSE(window_util::HasNegativePadding(*window));
    EXPECT_FALSE(window_util::HasBaseDilation(*window));
    EXPECT_FALSE(window_util::HasWindowReversal(*window));

    // The window describes the forward convolution of an input and a filter.
    // The shapes of the three tensors have to agree with it. For a backward
    // convolution the result of `conv` is the input or the filter.
    const ConvolutionDimensionNumbers& dnums =
        conv->convolution_dimension_numbers();
    for (int i = 0; i < window->dimensions_size(); ++i) {
      const int64_t lhs_size = conv->operand(0)->shape().dimensions(
          dnums.input_spatial_dimensions(i));
      const int64_t rhs_size = conv->operand(1)->shape().dimensions(
          dnums.kernel_spatial_dimensions(i));
      const int64_t result_size =
          conv->shape().dimensions(dnums.output_spatial_dimensions(i));
      switch (conv->convolution_kind()) {
        case CONVOLUTION_KIND_FPROP:
          EXPECT_EQ(OutputSize(lhs_size, rhs_size, window->dimensions(i)),
                    result_size);
          break;
        case CONVOLUTION_KIND_DGRAD:
          EXPECT_EQ(OutputSize(result_size, rhs_size, window->dimensions(i)),
                    lhs_size);
          break;
        case CONVOLUTION_KIND_WGRAD:
          EXPECT_EQ(OutputSize(lhs_size, result_size, window->dimensions(i)),
                    rhs_size);
          break;
        default:
          FAIL() << "The convolution has no kind.";
      }
    }
  }

  // Turns `conv` into the convolution without a kind that computes the same.
  // A backward-input convolution reads its filter reversed.
  static void RemoveKind(HloConvolutionInstruction* conv) {
    if (conv->convolution_kind() == CONVOLUTION_KIND_DGRAD) {
      HloInstruction* filter = conv->mutable_operand(1);
      HloInstruction* reversed_filter = conv->parent()->AddInstruction(
          HloInstruction::CreateReverse(filter->shape(), filter,
                                        conv->convolution_dimension_numbers()
                                            .kernel_spatial_dimensions()));
      ASSERT_OK(conv->ReplaceOperandWith(1, reversed_filter));
    }
    conv->set_convolution_kind(CONVOLUTION_KIND_UNSET);
  }

  // Runs the passes of the ROCm compiler that lower convolutions.
  static void RunConvolutionPasses(HloModule* module, bool* legalized) {
    const se::GpuComputeCapability cc = RocmComputeCapability();
    ASSERT_OK(ConvKindAssignment(cc).Run(module));
    ASSERT_OK(ConvRewriter(cc).Run(module));
    ASSERT_OK_AND_ASSIGN(*legalized, ConvPaddingLegalization().Run(module));
    ASSERT_OK(CudnnFusedConvRewriter(cc, se::dnn::VersionInfo{},
                                     se::SemanticVersion{7, 1, 0})
                  .Run(module));
  }
};

TEST_P(HipDnnConvPaddingTest, WindowIsLegalAndResultIsUnchanged) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       Parse(GetParam().hlo));
  const std::vector<Literal> arguments = MakeArguments(*module);
  ASSERT_OK_AND_ASSIGN(Literal expected,
                       HloEvaluator().Evaluate(*module, arguments));

  bool legalized = false;
  ASSERT_NO_FATAL_FAILURE(RunConvolutionPasses(module.get(), &legalized));
  EXPECT_EQ(legalized, GetParam().legalized);
  SCOPED_TRACE(module->ToString());

  // hipDNN gets the convolution: it has a kind and is no custom call.
  const std::vector<HloInstruction*> convs =
      FindInstructions(module.get(), HloOpcode::kConvolution);
  ASSERT_EQ(convs.size(), 1);
  EXPECT_THAT(FindInstructions(module.get(), HloOpcode::kCustomCall),
              ::testing::IsEmpty());
  HloConvolutionInstruction* conv =
      Cast<HloConvolutionInstruction>(convs.front());
  EXPECT_EQ(conv->convolution_kind(), GetParam().kind);
  ASSERT_NO_FATAL_FAILURE(ExpectLegalWindow(conv));

  // The convolution is in its final form.
  EXPECT_THAT(ConvPaddingLegalization().Run(module.get()),
              absl_testing::IsOkAndHolds(false));

  ASSERT_NO_FATAL_FAILURE(RemoveKind(conv));
  ASSERT_OK_AND_ASSIGN(Literal actual,
                       HloEvaluator().Evaluate(*module, arguments));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected, actual));
}

const HipDnnPaddingCase kHipDnnPaddingCases[] = {
    // Forward convolutions.
    {"ForwardSymmetricPadding", R"(
    HloModule m
    ENTRY e {
      input = f32[2,3,7,8] parameter(0)
      filter = f32[4,3,3,3] parameter(1)
      ROOT conv = f32[2,4,7,8] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_oi01->bf01
    })",
     CONVOLUTION_KIND_FPROP, false},
    {"ForwardAsymmetricPadding", R"(
    HloModule m
    ENTRY e {
      input = f32[2,3,7,8] parameter(0)
      filter = f32[4,3,3,3] parameter(1)
      ROOT conv = f32[2,4,6,9] convolution(input, filter), window={size=3x3 pad=0_1x1_2}, dim_labels=bf01_oi01->bf01
    })",
     CONVOLUTION_KIND_FPROP, true},
    {"ForwardNegativePadding", R"(
    HloModule m
    ENTRY e {
      input = f32[2,3,7,8] parameter(0)
      filter = f32[4,3,3,3] parameter(1)
      ROOT conv = f32[2,4,3,5] convolution(input, filter), window={size=3x3 pad=-1_-1x-1_0}, dim_labels=bf01_oi01->bf01
    })",
     CONVOLUTION_KIND_FPROP, true},
    {"ForwardPositiveAndNegativePadding", R"(
    HloModule m
    ENTRY e {
      input = f32[2,3,7,8] parameter(0)
      filter = f32[4,3,3,3] parameter(1)
      ROOT conv = f32[2,4,6,7] convolution(input, filter), window={size=3x3 pad=2_-1x0_1}, dim_labels=bf01_oi01->bf01
    })",
     CONVOLUTION_KIND_FPROP, true},
    {"ForwardStrideWithSamePadding", R"(
    HloModule m
    ENTRY e {
      input = f32[2,3,7,8] parameter(0)
      filter = f32[4,3,3,3] parameter(1)
      ROOT conv = f32[2,4,4,4] convolution(input, filter), window={size=3x3 stride=2x2 pad=1_1x0_1}, dim_labels=bf01_oi01->bf01
    })",
     CONVOLUTION_KIND_FPROP, true},
    {"ForwardBaseDilation", R"(
    HloModule m
    ENTRY e {
      input = f32[2,3,7,8] parameter(0)
      filter = f32[4,3,3,3] parameter(1)
      ROOT conv = f32[2,4,13,15] convolution(input, filter), window={size=3x3 pad=1_1x1_1 lhs_dilate=2x2}, dim_labels=bf01_oi01->bf01
    })",
     CONVOLUTION_KIND_FPROP, true},
    {"ForwardWindowDilationWithSymmetricPadding", R"(
    HloModule m
    ENTRY e {
      input = f32[2,3,7,8] parameter(0)
      filter = f32[4,3,3,3] parameter(1)
      ROOT conv = f32[2,4,7,8] convolution(input, filter), window={size=3x3 pad=2_2x2_2 rhs_dilate=2x2}, dim_labels=bf01_oi01->bf01
    })",
     CONVOLUTION_KIND_FPROP, false},
    {"ForwardWindowDilationWithAsymmetricPadding", R"(
    HloModule m
    ENTRY e {
      input = f32[2,3,7,8] parameter(0)
      filter = f32[4,3,3,3] parameter(1)
      ROOT conv = f32[2,4,6,7] convolution(input, filter), window={size=3x3 pad=1_2x2_1 rhs_dilate=2x2}, dim_labels=bf01_oi01->bf01
    })",
     CONVOLUTION_KIND_FPROP, true},
    {"ForwardBaseAndWindowDilationWithAsymmetricPadding", R"(
    HloModule m
    ENTRY e {
      input = f32[2,3,7,8] parameter(0)
      filter = f32[4,3,3,3] parameter(1)
      ROOT conv = f32[2,4,12,12] convolution(input, filter), window={size=3x3 pad=1_2x0_1 lhs_dilate=2x2 rhs_dilate=2x2}, dim_labels=bf01_oi01->bf01
    })",
     CONVOLUTION_KIND_FPROP, true},
    {"ForwardOneSpatialDimension", R"(
    HloModule m
    ENTRY e {
      input = f32[2,3,8] parameter(0)
      filter = f32[4,3,3] parameter(1)
      ROOT conv = f32[2,4,7] convolution(input, filter), window={size=3 pad=0_1}, dim_labels=bf0_oi0->bf0
    })",
     CONVOLUTION_KIND_FPROP, true},
    {"ForwardThreeSpatialDimensions", R"(
    HloModule m
    ENTRY e {
      input = f32[1,2,4,5,6] parameter(0)
      filter = f32[3,2,2,2,2] parameter(1)
      ROOT conv = f32[1,3,4,5,7] convolution(input, filter), window={size=2x2x2 pad=0_1x1_0x1_1}, dim_labels=bf012_oi012->bf012
    })",
     CONVOLUTION_KIND_FPROP, true},
    {"ForwardDepthwise", R"(
    HloModule m
    ENTRY e {
      input = f32[2,4,7,8] parameter(0)
      filter = f32[4,1,3,3] parameter(1)
      ROOT conv = f32[2,4,6,9] convolution(input, filter), window={size=3x3 pad=0_1x1_2}, dim_labels=bf01_oi01->bf01, feature_group_count=4
    })",
     CONVOLUTION_KIND_FPROP, true},
    {"ForwardBatchGroups", R"(
    HloModule m
    ENTRY e {
      input = f32[4,3,7,8] parameter(0)
      filter = f32[4,3,3,3] parameter(1)
      ROOT conv = f32[2,4,6,9] convolution(input, filter), window={size=3x3 pad=0_1x1_2}, dim_labels=bf01_oi01->bf01, batch_group_count=2
    })",
     CONVOLUTION_KIND_FPROP, true},
    // Backward-input convolutions. Their padding is derived from the padding
    // and the shapes of the pattern; the stride is its base dilation.
    {"BackwardInputSymmetricPadding", R"(
    HloModule m
    ENTRY e {
      gradients = f32[2,4,7,8] parameter(0)
      filter = f32[4,3,3,3] parameter(1)
      reverse = f32[4,3,3,3] reverse(filter), dimensions={2,3}
      ROOT conv = f32[2,3,7,8] convolution(gradients, reverse), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_io01->bf01
    })",
     CONVOLUTION_KIND_DGRAD, false},
    {"BackwardInputStrideWithSamePadding", R"(
    HloModule m
    ENTRY e {
      gradients = f32[2,4,7,7] parameter(0)
      filter = f32[4,3,3,3] parameter(1)
      reverse = f32[4,3,3,3] reverse(filter), dimensions={2,3}
      ROOT conv = f32[2,3,14,14] convolution(gradients, reverse), window={size=3x3 pad=2_1x2_1 lhs_dilate=2x2}, dim_labels=bf01_io01->bf01
    })",
     CONVOLUTION_KIND_DGRAD, true},
    {"BackwardInputLowPaddingLargerThanHighPadding", R"(
    HloModule m
    ENTRY e {
      gradients = f32[2,4,7,8] parameter(0)
      filter = f32[4,3,3,3] parameter(1)
      reverse = f32[4,3,3,3] reverse(filter), dimensions={2,3}
      ROOT conv = f32[2,3,6,7] convolution(gradients, reverse), window={size=3x3 pad=0_1x0_1}, dim_labels=bf01_io01->bf01
    })",
     CONVOLUTION_KIND_DGRAD, true},
    {"BackwardInputOneByOneFilter", R"(
    HloModule m
    ENTRY e {
      gradients = f32[2,4,3,3] parameter(0)
      filter = f32[4,3,1,1] parameter(1)
      ROOT conv = f32[2,3,5,5] convolution(gradients, filter), window={size=1x1 lhs_dilate=2x2}, dim_labels=bf01_io01->bf01
    })",
     CONVOLUTION_KIND_DGRAD, false},
    {"BackwardInputConstantFilter", R"(
    HloModule m
    ENTRY e {
      gradients = f32[2,2,5,5] parameter(0)
      filter = f32[2,2,2,2] constant({ { { {1, 2}, {-1, 0} }, { {2, -2}, {1, 1} } }, { { {0, 1}, {2, -1} }, { {-2, 1}, {1, 2} } } })
      ROOT conv = f32[2,2,10,10] convolution(gradients, filter), window={size=2x2 pad=1_1x1_1 lhs_dilate=2x2}, dim_labels=bf01_01oi->bf01
    })",
     CONVOLUTION_KIND_DGRAD, false},
    {"BackwardInputOneSpatialDimension", R"(
    HloModule m
    ENTRY e {
      gradients = f32[2,4,5] parameter(0)
      filter = f32[4,3,3] parameter(1)
      reverse = f32[4,3,3] reverse(filter), dimensions={2}
      ROOT conv = f32[2,3,10] convolution(gradients, reverse), window={size=3 pad=2_1 lhs_dilate=2}, dim_labels=bf0_io0->bf0
    })",
     CONVOLUTION_KIND_DGRAD, true},
    {"BackwardInputThreeSpatialDimensions", R"(
    HloModule m
    ENTRY e {
      gradients = f32[1,2,3,4,5] parameter(0)
      filter = f32[2,3,2,2,2] parameter(1)
      reverse = f32[2,3,2,2,2] reverse(filter), dimensions={2,3,4}
      ROOT conv = f32[1,3,4,5,6] convolution(gradients, reverse), window={size=2x2x2 pad=1_1x1_1x1_1}, dim_labels=bf012_io012->bf012
    })",
     CONVOLUTION_KIND_DGRAD, false},
    // Patterns of a backward-input convolution whose padding would be
    // negative. They are forward convolutions of the reversed filter.
    {"BackwardInputNegativeHighPadding", R"(
    HloModule m
    ENTRY e {
      gradients = f32[2,4,7,8] parameter(0)
      filter = f32[4,3,3,3] parameter(1)
      reverse = f32[4,3,3,3] reverse(filter), dimensions={2,3}
      ROOT conv = f32[2,3,8,9] convolution(gradients, reverse), window={size=3x3 pad=0_3x0_3}, dim_labels=bf01_io01->bf01
    })",
     CONVOLUTION_KIND_FPROP, true},
    {"BackwardInputNegativeLowPadding", R"(
    HloModule m
    ENTRY e {
      gradients = f32[2,4,4,4] parameter(0)
      filter = f32[4,3,3,3] parameter(1)
      reverse = f32[4,3,3,3] reverse(filter), dimensions={2,3}
      ROOT conv = f32[2,3,10,10] convolution(gradients, reverse), window={size=3x3 pad=3_2x3_2 lhs_dilate=2x2}, dim_labels=bf01_io01->bf01
    })",
     CONVOLUTION_KIND_FPROP, true},
    // Backward-filter convolutions. The stride is the window dilation of the
    // pattern.
    {"BackwardFilterSymmetricPadding", R"(
    HloModule m
    ENTRY e {
      activations = f32[2,3,7,8] parameter(0)
      gradients = f32[2,4,7,8] parameter(1)
      ROOT conv = f32[4,3,3,3] convolution(activations, gradients), window={size=7x8 pad=1_1x1_1}, dim_labels=fb01_io01->fb01
    })",
     CONVOLUTION_KIND_WGRAD, false},
    {"BackwardFilterStrideWithSamePadding", R"(
    HloModule m
    ENTRY e {
      activations = f32[2,3,8,8] parameter(0)
      gradients = f32[2,4,4,4] parameter(1)
      ROOT conv = f32[4,3,3,3] convolution(activations, gradients), window={size=4x4 pad=0_1x0_1 rhs_dilate=2x2}, dim_labels=fb01_io01->fb01
    })",
     CONVOLUTION_KIND_WGRAD, true},
    {"BackwardFilterNegativePadding", R"(
    HloModule m
    ENTRY e {
      activations = f32[2,3,10,10] parameter(0)
      gradients = f32[2,4,4,4] parameter(1)
      ROOT conv = f32[4,3,3,3] convolution(activations, gradients), window={size=4x4 pad=0_-1x0_-1 rhs_dilate=2x2}, dim_labels=fb01_io01->fb01
    })",
     CONVOLUTION_KIND_WGRAD, true},
    {"BackwardFilterStrideWithLowPaddingOnly", R"(
    HloModule m
    ENTRY e {
      activations = f32[2,3,8,8] parameter(0)
      gradients = f32[2,4,4,4] parameter(1)
      ROOT conv = f32[4,3,3,3] convolution(activations, gradients), window={size=4x4 pad=1_0x1_0 rhs_dilate=2x2}, dim_labels=fb01_io01->fb01
    })",
     CONVOLUTION_KIND_WGRAD, true},
    {"BackwardFilterBatchGroups", R"(
    HloModule m
    ENTRY e {
      activations = f32[2,4,7,8] parameter(0)
      gradients = f32[2,6,7,8] parameter(1)
      ROOT conv = f32[6,2,3,3] convolution(activations, gradients), window={size=7x8 pad=0_2x1_1}, dim_labels=fb01_io01->fb01, batch_group_count=2
    })",
     CONVOLUTION_KIND_WGRAD, true},
    {"BackwardFilterOneSpatialDimension", R"(
    HloModule m
    ENTRY e {
      activations = f32[2,3,8] parameter(0)
      gradients = f32[2,4,4] parameter(1)
      ROOT conv = f32[4,3,3] convolution(activations, gradients), window={size=4 pad=0_1 rhs_dilate=2}, dim_labels=fb0_io0->fb0
    })",
     CONVOLUTION_KIND_WGRAD, true},
    {"BackwardFilterThreeSpatialDimensions", R"(
    HloModule m
    ENTRY e {
      activations = f32[2,3,4,5,6] parameter(0)
      gradients = f32[2,4,4,5,6] parameter(1)
      ROOT conv = f32[4,3,3,3,3] convolution(activations, gradients), window={size=4x5x6 pad=1_1x1_1x1_1}, dim_labels=fb012_io012->fb012
    })",
     CONVOLUTION_KIND_WGRAD, false},
    // The backward-filter convolution of a transposed convolution.
    {"BackwardFilterOfTransposedConvolution", R"(
    HloModule m
    ENTRY e {
      x = f32[2,4,4,3] parameter(0)
      dy = f32[2,8,8,5] parameter(1)
      ROOT conv = f32[3,3,3,5] convolution(x, dy), window={size=8x8 pad=1_2x1_2 lhs_dilate=2x2}, dim_labels=f01b_i01o->01bf
    })",
     CONVOLUTION_KIND_WGRAD, true},
};

INSTANTIATE_TEST_SUITE_P(
    All, HipDnnConvPaddingTest, ::testing::ValuesIn(kHipDnnPaddingCases),
    [](const ::testing::TestParamInfo<HipDnnPaddingCase>& info) {
      return info.param.name;
    });

// A convolution hipDNN does not support becomes a MIOpen custom call, also
// next to one hipDNN supports.
TEST_F(HipDnnConvPaddingTest, UnsupportedConvolutionIsLoweredToMIOpen) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module, Parse(R"(
    HloModule m
    ENTRY e {
      input = f32[2,3,7,8] parameter(0)
      filter = f32[4,3,3,3] parameter(1)
      input_f64 = f64[2,3,7,8] parameter(2)
      filter_f64 = f64[4,3,3,3] parameter(3)
      conv = f32[2,4,6,9] convolution(input, filter), window={size=3x3 pad=0_1x1_2}, dim_labels=bf01_oi01->bf01
      conv_f64 = f64[2,4,6,9] convolution(input_f64, filter_f64), window={size=3x3 pad=0_1x1_2}, dim_labels=bf01_oi01->bf01
      ROOT tuple = (f32[2,4,6,9], f64[2,4,6,9]) tuple(conv, conv_f64)
    })"));
  bool legalized = false;
  ASSERT_NO_FATAL_FAILURE(RunConvolutionPasses(module.get(), &legalized));
  EXPECT_TRUE(legalized);

  const HloInstruction* conv;
  const HloInstruction* custom_call;
  ASSERT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Tuple(
          m::Convolution(&conv, m::Pad(m::Parameter(0), m::Op()),
                         m::Parameter(1)),
          m::GetTupleElement(
              m::CustomCall(&custom_call, {kCudnnConvForwardCallTarget},
                            m::Pad(m::Parameter(2), m::Op()), m::Parameter(3)),
              0))));
  EXPECT_EQ(Cast<HloConvolutionInstruction>(conv)->convolution_kind(),
            CONVOLUTION_KIND_FPROP);
  ASSERT_NO_FATAL_FAILURE(
      ExpectLegalWindow(Cast<HloConvolutionInstruction>(conv)));
  EXPECT_FALSE(window_util::HasPadding(custom_call->window()));
}

}  // anonymous namespace
}  // namespace gpu
}  // namespace xla
