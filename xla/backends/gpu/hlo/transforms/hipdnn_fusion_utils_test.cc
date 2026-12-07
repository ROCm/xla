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

#include "xla/backends/gpu/hlo/transforms/hipdnn_fusion_utils.h"

#include <memory>
#include <optional>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/sycl/oneapi_compute_capability.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::testing::TestParamInfo;
using ::testing::ValuesIn;
using ::testing::WithParamInterface;

TEST(IsHipDnnConvFusionEnabledTest, RequiresRocmAndFlag) {
  const se::GpuComputeCapability rocm{se::RocmComputeCapability("gfx950")};
  const se::GpuComputeCapability cuda{se::CudaComputeCapability::Hopper()};
  const se::GpuComputeCapability oneapi{se::OneAPIComputeCapability()};

  DebugOptions debug_options;
  EXPECT_FALSE(IsHipDnnConvFusionEnabled(debug_options, rocm));

  debug_options.set_xla_gpu_enable_hipdnn(true);
  EXPECT_TRUE(IsHipDnnConvFusionEnabled(debug_options, rocm));
  EXPECT_FALSE(IsHipDnnConvFusionEnabled(debug_options, cuda));
  EXPECT_FALSE(IsHipDnnConvFusionEnabled(debug_options, oneapi));
  EXPECT_FALSE(
      IsHipDnnConvFusionEnabled(debug_options, se::GpuComputeCapability()));

  debug_options.set_xla_gpu_enable_hipdnn(false);
  EXPECT_FALSE(IsHipDnnConvFusionEnabled(debug_options, rocm));
}

TEST(IsHipDnnConvFusionEnabledTest, IsIndependentOfCudnnConvFusionFlag) {
  const se::GpuComputeCapability rocm{se::RocmComputeCapability("gfx950")};
  DebugOptions debug_options;
  debug_options.set_xla_gpu_experimental_enable_conv_fusion(true);
  EXPECT_FALSE(IsHipDnnConvFusionEnabled(debug_options, rocm));
}

class HipDnnFusionUtilsTest : public HloHardwareIndependentTestBase {
 protected:
  // Parses `hlo` and returns its convolution.
  const HloInstruction* ParseConvolution(absl::string_view hlo) {
    auto module = ParseAndReturnVerifiedModule(hlo);
    EXPECT_OK(module);
    if (!module.ok()) {
      return nullptr;
    }
    module_ = std::move(*module);
    const HloInstruction* conv = hlo_query::GetFirstInstructionWithOpcode(
        *module_->entry_computation(), HloOpcode::kConvolution);
    EXPECT_NE(conv, nullptr);
    return conv;
  }

  // Returns the epilogue of the convolution of `hlo`.
  std::optional<HipDnnConvEpilogue> MatchEpilogue(absl::string_view hlo) {
    const HloInstruction* conv = ParseConvolution(hlo);
    if (conv == nullptr) {
      return std::nullopt;
    }
    return MatchHipDnnConvEpilogue(*conv);
  }

  const HloInstruction* Find(absl::string_view name) const {
    return FindInstruction(module_.get(), name);
  }

  std::unique_ptr<VerifiedHloModule> module_;
};

struct ConvSupportCase {
  std::string name;
  // The instructions of the entry computation. One of them is a convolution.
  std::string hlo;
  bool supported;
};

class IsConvSupportedByHipDnnTest : public HipDnnFusionUtilsTest,
                                    public WithParamInterface<ConvSupportCase> {
};

TEST_P(IsConvSupportedByHipDnnTest, Convolution) {
  const HloInstruction* conv = ParseConvolution(
      absl::StrCat("HloModule m\nENTRY e {\n", GetParam().hlo, "\n}"));
  ASSERT_NE(conv, nullptr);
  EXPECT_EQ(IsConvSupportedByHipDnn(*conv), GetParam().supported)
      << conv->ToString();
}

const ConvSupportCase kConvSupportCases[] = {
    // Element types.
    {"F32", R"(
      input = f32[2,8,8,3] parameter(0)
      filter = f32[3,3,3,16] parameter(1)
      ROOT conv = f32[2,8,8,16] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f)",
     true},
    {"F16", R"(
      input = f16[2,8,8,3] parameter(0)
      filter = f16[3,3,3,16] parameter(1)
      ROOT conv = f16[2,8,8,16] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f)",
     true},
    {"BF16", R"(
      input = bf16[2,8,8,3] parameter(0)
      filter = bf16[3,3,3,16] parameter(1)
      ROOT conv = bf16[2,8,8,16] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f)",
     true},
    {"F64", R"(
      input = f64[2,8,8,3] parameter(0)
      filter = f64[3,3,3,16] parameter(1)
      ROOT conv = f64[2,8,8,16] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f)",
     false},
    {"F8E4M3FN", R"(
      input = f8e4m3fn[2,8,8,3] parameter(0)
      filter = f8e4m3fn[3,3,3,16] parameter(1)
      ROOT conv = f8e4m3fn[2,8,8,16] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f)",
     false},
    {"F8E5M2", R"(
      input = f8e5m2[2,8,8,3] parameter(0)
      filter = f8e5m2[3,3,3,16] parameter(1)
      ROOT conv = f8e5m2[2,8,8,16] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f)",
     false},
    {"S8", R"(
      input = s8[2,8,8,3] parameter(0)
      filter = s8[3,3,3,16] parameter(1)
      ROOT conv = s8[2,8,8,16] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f)",
     false},
    {"S32", R"(
      input = s32[2,8,8,3] parameter(0)
      filter = s32[3,3,3,16] parameter(1)
      ROOT conv = s32[2,8,8,16] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f)",
     false},
    {"S8OperandsS32Result", R"(
      input = s8[2,8,8,3] parameter(0)
      filter = s8[3,3,3,16] parameter(1)
      ROOT conv = s32[2,8,8,16] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f)",
     false},
    {"C64", R"(
      input = c64[2,8,8,3] parameter(0)
      filter = c64[3,3,3,16] parameter(1)
      ROOT conv = c64[2,8,8,16] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f)",
     false},
    {"F16InputF32Filter", R"(
      input = f16[2,8,8,3] parameter(0)
      filter = f32[3,3,3,16] parameter(1)
      ROOT conv = f32[2,8,8,16] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f)",
     false},
    {"F32InputBF16Filter", R"(
      input = f32[2,8,8,3] parameter(0)
      filter = bf16[3,3,3,16] parameter(1)
      ROOT conv = f32[2,8,8,16] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f)",
     false},
    {"F16OperandsF32Result", R"(
      input = f16[2,8,8,3] parameter(0)
      filter = f16[3,3,3,16] parameter(1)
      ROOT conv = f32[2,8,8,16] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f)",
     false},
    {"F16InputBF16Filter", R"(
      input = f16[2,8,8,3] parameter(0)
      filter = bf16[3,3,3,16] parameter(1)
      ROOT conv = f16[2,8,8,16] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f)",
     false},
    // Number of spatial dimensions.
    {"NoSpatialDimension", R"(
      input = f32[2,3] parameter(0)
      filter = f32[3,16] parameter(1)
      ROOT conv = f32[2,16] convolution(input, filter), dim_labels=bf_io->bf)",
     false},
    {"OneSpatialDimension", R"(
      input = f32[2,8,3] parameter(0)
      filter = f32[3,3,16] parameter(1)
      ROOT conv = f32[2,8,16] convolution(input, filter), window={size=3 pad=1_1}, dim_labels=b0f_0io->b0f)",
     true},
    {"ThreeSpatialDimensions", R"(
      input = f32[2,3,8,8,8] parameter(0)
      filter = f32[16,3,3,3,3] parameter(1)
      ROOT conv = f32[2,16,8,8,8] convolution(input, filter), window={size=3x3x3 pad=1_1x1_1x1_1}, dim_labels=bf012_oi012->bf012)",
     true},
    {"FourSpatialDimensions", R"(
      input = f32[2,3,4,4,4,4] parameter(0)
      filter = f32[16,3,3,3,3,3] parameter(1)
      ROOT conv = f32[2,16,4,4,4,4] convolution(input, filter), window={size=3x3x3x3 pad=1_1x1_1x1_1x1_1}, dim_labels=bf0123_oi0123->bf0123)",
     false},
    // Window reversal.
    {"AllDimensionsReversed", R"(
      input = f32[2,8,8,3] parameter(0)
      filter = f32[3,3,3,16] parameter(1)
      ROOT conv = f32[2,8,8,16] convolution(input, filter), window={size=3x3 pad=1_1x1_1 rhs_reversal=1x1}, dim_labels=b01f_01io->b01f)",
     false},
    {"OneDimensionReversed", R"(
      input = f32[2,8,8,3] parameter(0)
      filter = f32[3,3,3,16] parameter(1)
      ROOT conv = f32[2,8,8,16] convolution(input, filter), window={size=3x3 pad=1_1x1_1 rhs_reversal=0x1}, dim_labels=b01f_01io->b01f)",
     false},
    {"OneSpatialDimensionReversed", R"(
      input = f32[2,8,3] parameter(0)
      filter = f32[3,3,16] parameter(1)
      ROOT conv = f32[2,8,16] convolution(input, filter), window={size=3 pad=1_1 rhs_reversal=1}, dim_labels=b0f_0io->b0f)",
     false},
    // Empty tensors.
    {"EmptyInput", R"(
      input = f32[0,8,8,3] parameter(0)
      filter = f32[3,3,3,16] parameter(1)
      ROOT conv = f32[0,8,8,16] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f)",
     false},
    {"EmptyFilter", R"(
      input = f32[2,8,8,3] parameter(0)
      filter = f32[3,3,3,0] parameter(1)
      ROOT conv = f32[2,8,8,0] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f)",
     false},
    {"EmptyResult", R"(
      input = f32[2,2,2,3] parameter(0)
      filter = f32[3,3,3,16] parameter(1)
      ROOT conv = f32[2,0,0,16] convolution(input, filter), window={size=3x3}, dim_labels=b01f_01io->b01f)",
     false},
    // The geometry of the window is not restricted.
    {"Stride", R"(
      input = f32[2,9,9,3] parameter(0)
      filter = f32[3,3,3,16] parameter(1)
      ROOT conv = f32[2,4,4,16] convolution(input, filter), window={size=3x3 stride=2x2}, dim_labels=b01f_01io->b01f)",
     true},
    {"WindowDilation", R"(
      input = f32[2,8,8,3] parameter(0)
      filter = f32[3,3,3,16] parameter(1)
      ROOT conv = f32[2,8,8,16] convolution(input, filter), window={size=3x3 pad=2_2x2_2 rhs_dilate=2x2}, dim_labels=b01f_01io->b01f)",
     true},
    {"BaseDilation", R"(
      input = f32[2,8,8,3] parameter(0)
      filter = f32[3,3,3,16] parameter(1)
      ROOT conv = f32[2,15,15,16] convolution(input, filter), window={size=3x3 pad=1_1x1_1 lhs_dilate=2x2}, dim_labels=b01f_01io->b01f)",
     true},
    {"AsymmetricPadding", R"(
      input = f32[2,8,8,3] parameter(0)
      filter = f32[3,3,3,16] parameter(1)
      ROOT conv = f32[2,7,9,16] convolution(input, filter), window={size=3x3 pad=0_1x1_2}, dim_labels=b01f_01io->b01f)",
     true},
    {"NegativePadding", R"(
      input = f32[2,8,8,3] parameter(0)
      filter = f32[3,3,3,16] parameter(1)
      ROOT conv = f32[2,4,5,16] convolution(input, filter), window={size=3x3 pad=-1_-1x-1_0}, dim_labels=b01f_01io->b01f)",
     true},
    {"FeatureGroups", R"(
      input = f32[2,8,8,4] parameter(0)
      filter = f32[3,3,2,16] parameter(1)
      ROOT conv = f32[2,8,8,16] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, feature_group_count=2)",
     true},
    {"Depthwise", R"(
      input = f32[2,8,8,4] parameter(0)
      filter = f32[3,3,1,4] parameter(1)
      ROOT conv = f32[2,8,8,4] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, feature_group_count=4)",
     true},
    {"BatchGroups", R"(
      input = f32[4,4,4,1] parameter(0)
      filter = f32[2,2,1,2] parameter(1)
      ROOT conv = f32[2,2,2,2] convolution(input, filter), window={size=2x2 stride=2x2}, dim_labels=b01f_01io->b01f, batch_group_count=2)",
     true},
    {"FeatureDimensionFirst", R"(
      input = f32[2,3,8,8] parameter(0)
      filter = f32[16,3,3,3] parameter(1)
      ROOT conv = f32[2,16,8,8] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_oi01->bf01)",
     true},
    // The pattern of a backward-input convolution.
    {"ReversedFilterOperand", R"(
      output = f32[4,5,16,16] parameter(0)
      kernel = f32[5,3,7,7] parameter(1)
      reverse = f32[5,3,7,7] reverse(kernel), dimensions={2,3}
      ROOT conv = f32[4,3,16,16] convolution(output, reverse), window={size=7x7 pad=3_3x3_3}, dim_labels=bf01_io01->bf01)",
     true},
    // The pattern of a backward-filter convolution.
    {"GradientsAsFilter", R"(
      activations = f32[8,120,256,256] parameter(0)
      gradients = f32[8,120,256,256] parameter(1)
      ROOT conv = f32[120,120,3,3] convolution(activations, gradients), window={size=256x256 pad=1_1x1_1}, dim_labels=fb01_io01->fb01)",
     true},
};

INSTANTIATE_TEST_SUITE_P(All, IsConvSupportedByHipDnnTest,
                         ValuesIn(kConvSupportCases),
                         [](const TestParamInfo<ConvSupportCase>& info) {
                           return info.param.name;
                         });

TEST_F(HipDnnFusionUtilsTest, IsConvSupportedByHipDnnRejectsOtherInstructions) {
  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(R"(
    HloModule m
    ENTRY e {
      lhs = f32[8,16] parameter(0)
      rhs = f32[16,4] parameter(1)
      ROOT dot = f32[8,4] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    })"));
  EXPECT_FALSE(IsConvSupportedByHipDnn(*Find("dot")));
  EXPECT_FALSE(IsConvSupportedByHipDnn(*Find("lhs")));
}

// Convolutions with sparse or block-scaled operands have more than two
// operands.
TEST_F(HipDnnFusionUtilsTest,
       IsConvSupportedByHipDnnRejectsMoreThanTwoOperands) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(R"(
    HloModule m
    ENTRY e {
      input = f32[2,8,8,3] parameter(0)
      filter = f32[3,3,3,16] parameter(1)
      extra = f32[3,3,3,16] parameter(2)
      ROOT conv = f32[2,8,8,16] convolution(input, filter, extra), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f
    })"));
  const HloInstruction* conv = module->entry_computation()->root_instruction();
  ASSERT_EQ(conv->opcode(), HloOpcode::kConvolution);
  ASSERT_EQ(conv->operand_count(), 3);
  EXPECT_FALSE(IsConvSupportedByHipDnn(*conv));
}

// A forward convolution with the feature dimension last and with the feature
// dimension first. The epilogue under test follows it.
constexpr absl::string_view kFeatureLastConv = R"(
    HloModule m
    ENTRY e {
      input = f32[2,8,8,3] parameter(0)
      filter = f32[3,3,3,16] parameter(1)
      bias = f32[16] parameter(2)
      conv = f32[2,8,8,16] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, convolution_kind=fprop
      zero = f32[] constant(0)
      zeros = f32[2,8,8,16] broadcast(zero), dimensions={}
      bias_broadcast = f32[2,8,8,16] broadcast(bias), dimensions={3}
)";

constexpr absl::string_view kFeatureFirstConv = R"(
    HloModule m
    ENTRY e {
      input = f32[2,3,8,8] parameter(0)
      filter = f32[16,3,3,3] parameter(1)
      bias = f32[16] parameter(2)
      conv = f32[2,16,8,8] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_oi01->bf01, convolution_kind=fprop
      zero = f32[] constant(0)
      zeros = f32[2,16,8,8] broadcast(zero), dimensions={}
      bias_broadcast = f32[2,16,8,8] broadcast(bias), dimensions={1}
)";

TEST_F(HipDnnFusionUtilsTest, MatchesRelu) {
  std::optional<HipDnnConvEpilogue> epilogue =
      MatchEpilogue(absl::StrCat(kFeatureLastConv, R"(
      ROOT relu = f32[2,8,8,16] maximum(conv, zeros)
    })"));
  ASSERT_TRUE(epilogue.has_value());
  EXPECT_EQ(epilogue->bias_add, nullptr);
  EXPECT_EQ(epilogue->bias_broadcast, nullptr);
  EXPECT_EQ(epilogue->bias, nullptr);
  EXPECT_EQ(epilogue->activation, Find("relu"));
  EXPECT_FALSE(epilogue->clamp_bounds.has_value());
}

TEST_F(HipDnnFusionUtilsTest, MatchesReluWithZerosAsFirstOperand) {
  std::optional<HipDnnConvEpilogue> epilogue =
      MatchEpilogue(absl::StrCat(kFeatureLastConv, R"(
      ROOT relu = f32[2,8,8,16] maximum(zeros, conv)
    })"));
  ASSERT_TRUE(epilogue.has_value());
  EXPECT_EQ(epilogue->bias_add, nullptr);
  EXPECT_EQ(epilogue->activation, Find("relu"));
  EXPECT_FALSE(epilogue->clamp_bounds.has_value());
}

TEST_F(HipDnnFusionUtilsTest, MatchesBiasAndRelu) {
  std::optional<HipDnnConvEpilogue> epilogue =
      MatchEpilogue(absl::StrCat(kFeatureLastConv, R"(
      sum = f32[2,8,8,16] add(conv, bias_broadcast)
      ROOT relu = f32[2,8,8,16] maximum(sum, zeros)
    })"));
  ASSERT_TRUE(epilogue.has_value());
  EXPECT_EQ(epilogue->bias_add, Find("sum"));
  EXPECT_EQ(epilogue->bias_broadcast, Find("bias_broadcast"));
  EXPECT_EQ(epilogue->bias, Find("bias"));
  EXPECT_EQ(epilogue->activation, Find("relu"));
  EXPECT_FALSE(epilogue->clamp_bounds.has_value());
}

TEST_F(HipDnnFusionUtilsTest, MatchesBiasAsFirstOperandOfAdd) {
  std::optional<HipDnnConvEpilogue> epilogue =
      MatchEpilogue(absl::StrCat(kFeatureLastConv, R"(
      sum = f32[2,8,8,16] add(bias_broadcast, conv)
      ROOT relu = f32[2,8,8,16] maximum(zeros, sum)
    })"));
  ASSERT_TRUE(epilogue.has_value());
  EXPECT_EQ(epilogue->bias_add, Find("sum"));
  EXPECT_EQ(epilogue->bias_broadcast, Find("bias_broadcast"));
  EXPECT_EQ(epilogue->bias, Find("bias"));
  EXPECT_EQ(epilogue->activation, Find("relu"));
}

TEST_F(HipDnnFusionUtilsTest, MatchesBiasOnFirstFeatureDimension) {
  std::optional<HipDnnConvEpilogue> epilogue =
      MatchEpilogue(absl::StrCat(kFeatureFirstConv, R"(
      sum = f32[2,16,8,8] add(conv, bias_broadcast)
      ROOT relu = f32[2,16,8,8] maximum(sum, zeros)
    })"));
  ASSERT_TRUE(epilogue.has_value());
  EXPECT_EQ(epilogue->bias_add, Find("sum"));
  EXPECT_EQ(epilogue->bias_broadcast, Find("bias_broadcast"));
  EXPECT_EQ(epilogue->bias, Find("bias"));
  EXPECT_EQ(epilogue->activation, Find("relu"));
}

TEST_F(HipDnnFusionUtilsTest, MatchesClampWithScalarBounds) {
  std::optional<HipDnnConvEpilogue> epilogue =
      MatchEpilogue(absl::StrCat(kFeatureLastConv, R"(
      six = f32[] constant(6)
      ROOT relu6 = f32[2,8,8,16] clamp(zero, conv, six)
    })"));
  ASSERT_TRUE(epilogue.has_value());
  EXPECT_EQ(epilogue->bias_add, nullptr);
  EXPECT_EQ(epilogue->activation, Find("relu6"));
  ASSERT_TRUE(epilogue->clamp_bounds.has_value());
  EXPECT_EQ(epilogue->clamp_bounds->lower, 0.0f);
  EXPECT_EQ(epilogue->clamp_bounds->upper, 6.0f);
}

TEST_F(HipDnnFusionUtilsTest, MatchesBiasAndClampWithBroadcastBounds) {
  std::optional<HipDnnConvEpilogue> epilogue =
      MatchEpilogue(absl::StrCat(kFeatureFirstConv, R"(
      lower = f32[] constant(-0.5)
      lowers = f32[2,16,8,8] broadcast(lower), dimensions={}
      upper = f32[] constant(1.25)
      uppers = f32[2,16,8,8] broadcast(upper), dimensions={}
      sum = f32[2,16,8,8] add(conv, bias_broadcast)
      ROOT clamp = f32[2,16,8,8] clamp(lowers, sum, uppers)
    })"));
  ASSERT_TRUE(epilogue.has_value());
  EXPECT_EQ(epilogue->bias_add, Find("sum"));
  EXPECT_EQ(epilogue->bias, Find("bias"));
  EXPECT_EQ(epilogue->activation, Find("clamp"));
  ASSERT_TRUE(epilogue->clamp_bounds.has_value());
  EXPECT_EQ(epilogue->clamp_bounds->lower, -0.5f);
  EXPECT_EQ(epilogue->clamp_bounds->upper, 1.25f);
}

TEST_F(HipDnnFusionUtilsTest, MatchesClampWithOneBroadcastBound) {
  std::optional<HipDnnConvEpilogue> epilogue =
      MatchEpilogue(absl::StrCat(kFeatureLastConv, R"(
      six = f32[] constant(6)
      ROOT relu6 = f32[2,8,8,16] clamp(zeros, conv, six)
    })"));
  ASSERT_TRUE(epilogue.has_value());
  ASSERT_TRUE(epilogue->clamp_bounds.has_value());
  EXPECT_EQ(epilogue->clamp_bounds->lower, 0.0f);
  EXPECT_EQ(epilogue->clamp_bounds->upper, 6.0f);
}

TEST_F(HipDnnFusionUtilsTest, MatchesClampWithEqualBounds) {
  std::optional<HipDnnConvEpilogue> epilogue =
      MatchEpilogue(absl::StrCat(kFeatureLastConv, R"(
      bound = f32[] constant(0.75)
      ROOT clamp = f32[2,8,8,16] clamp(bound, conv, bound)
    })"));
  ASSERT_TRUE(epilogue.has_value());
  ASSERT_TRUE(epilogue->clamp_bounds.has_value());
  EXPECT_EQ(epilogue->clamp_bounds->lower, 0.75f);
  EXPECT_EQ(epilogue->clamp_bounds->upper, 0.75f);
}

TEST_F(HipDnnFusionUtilsTest, MatchesClampWithNegativeBounds) {
  std::optional<HipDnnConvEpilogue> epilogue =
      MatchEpilogue(absl::StrCat(kFeatureLastConv, R"(
      lower = f32[] constant(-2)
      upper = f32[] constant(-0.5)
      ROOT clamp = f32[2,8,8,16] clamp(lower, conv, upper)
    })"));
  ASSERT_TRUE(epilogue.has_value());
  ASSERT_TRUE(epilogue->clamp_bounds.has_value());
  EXPECT_EQ(epilogue->clamp_bounds->lower, -2.0f);
  EXPECT_EQ(epilogue->clamp_bounds->upper, -0.5f);
}

TEST_F(HipDnnFusionUtilsTest, MatchesHalfPrecisionEpilogues) {
  for (absl::string_view type : {"f16", "bf16"}) {
    SCOPED_TRACE(type);
    std::optional<HipDnnConvEpilogue> epilogue =
        MatchEpilogue(absl::StrReplaceAll(R"(
    HloModule m
    ENTRY e {
      input = TYPE[2,8,8,3] parameter(0)
      filter = TYPE[3,3,3,16] parameter(1)
      bias = TYPE[16] parameter(2)
      conv = TYPE[2,8,8,16] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, convolution_kind=fprop
      bias_broadcast = TYPE[2,8,8,16] broadcast(bias), dimensions={3}
      sum = TYPE[2,8,8,16] add(conv, bias_broadcast)
      lower = TYPE[] constant(0.5)
      upper = TYPE[] constant(1.5)
      ROOT clamp = TYPE[2,8,8,16] clamp(lower, sum, upper)
    })",
                                          {{"TYPE", type}}));
    ASSERT_TRUE(epilogue.has_value());
    EXPECT_EQ(epilogue->bias_add, Find("sum"));
    EXPECT_EQ(epilogue->activation, Find("clamp"));
    ASSERT_TRUE(epilogue->clamp_bounds.has_value());
    EXPECT_EQ(epilogue->clamp_bounds->lower, 0.5f);
    EXPECT_EQ(epilogue->clamp_bounds->upper, 1.5f);
  }
}

TEST_F(HipDnnFusionUtilsTest, MatchesEpilogueOfOneDimensionalConvolution) {
  std::optional<HipDnnConvEpilogue> epilogue = MatchEpilogue(R"(
    HloModule m
    ENTRY e {
      input = f32[2,3,8] parameter(0)
      filter = f32[16,3,3] parameter(1)
      bias = f32[16] parameter(2)
      conv = f32[2,16,8] convolution(input, filter), window={size=3 pad=1_1}, dim_labels=bf0_oi0->bf0, convolution_kind=fprop
      bias_broadcast = f32[2,16,8] broadcast(bias), dimensions={1}
      sum = f32[2,16,8] add(conv, bias_broadcast)
      zero = f32[] constant(0)
      zeros = f32[2,16,8] broadcast(zero), dimensions={}
      ROOT relu = f32[2,16,8] maximum(sum, zeros)
    })");
  ASSERT_TRUE(epilogue.has_value());
  EXPECT_EQ(epilogue->bias_add, Find("sum"));
  EXPECT_EQ(epilogue->bias, Find("bias"));
  EXPECT_EQ(epilogue->activation, Find("relu"));
}

TEST_F(HipDnnFusionUtilsTest, MatchesEpilogueOfThreeDimensionalConvolution) {
  std::optional<HipDnnConvEpilogue> epilogue = MatchEpilogue(R"(
    HloModule m
    ENTRY e {
      input = f32[2,4,4,4,3] parameter(0)
      filter = f32[3,3,3,3,16] parameter(1)
      bias = f32[16] parameter(2)
      conv = f32[2,4,4,4,16] convolution(input, filter), window={size=3x3x3 pad=1_1x1_1x1_1}, dim_labels=b012f_012io->b012f, convolution_kind=fprop
      bias_broadcast = f32[2,4,4,4,16] broadcast(bias), dimensions={4}
      sum = f32[2,4,4,4,16] add(conv, bias_broadcast)
      zero = f32[] constant(0)
      zeros = f32[2,4,4,4,16] broadcast(zero), dimensions={}
      ROOT relu = f32[2,4,4,4,16] maximum(sum, zeros)
    })");
  ASSERT_TRUE(epilogue.has_value());
  EXPECT_EQ(epilogue->bias_add, Find("sum"));
  EXPECT_EQ(epilogue->activation, Find("relu"));
}

TEST_F(HipDnnFusionUtilsTest, MatchesEpilogueOfGroupedConvolution) {
  std::optional<HipDnnConvEpilogue> epilogue = MatchEpilogue(R"(
    HloModule m
    ENTRY e {
      input = f32[2,8,8,4] parameter(0)
      filter = f32[3,3,1,4] parameter(1)
      bias = f32[4] parameter(2)
      conv = f32[2,8,8,4] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, feature_group_count=4, convolution_kind=fprop
      bias_broadcast = f32[2,8,8,4] broadcast(bias), dimensions={3}
      sum = f32[2,8,8,4] add(conv, bias_broadcast)
      zero = f32[] constant(0)
      zeros = f32[2,8,8,4] broadcast(zero), dimensions={}
      ROOT relu = f32[2,8,8,4] maximum(sum, zeros)
    })");
  ASSERT_TRUE(epilogue.has_value());
  EXPECT_EQ(epilogue->bias_add, Find("sum"));
  EXPECT_EQ(epilogue->activation, Find("relu"));
}

// The bias may be any rank-1 instruction, also a constant: it is not part of
// the epilogue.
TEST_F(HipDnnFusionUtilsTest, MatchesAnyRankOneBias) {
  std::optional<HipDnnConvEpilogue> epilogue = MatchEpilogue(R"(
    HloModule m
    ENTRY e {
      input = f32[2,8,8,3] parameter(0)
      filter = f32[3,3,3,2] parameter(1)
      conv = f32[2,8,8,2] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, convolution_kind=fprop
      bias = f32[2] constant({1, 2})
      bias_broadcast = f32[2,8,8,2] broadcast(bias), dimensions={3}
      sum = f32[2,8,8,2] add(conv, bias_broadcast)
      zero = f32[] constant(0)
      zeros = f32[2,8,8,2] broadcast(zero), dimensions={}
      ROOT relu = f32[2,8,8,2] maximum(sum, zeros)
    })");
  ASSERT_TRUE(epilogue.has_value());
  EXPECT_EQ(epilogue->bias, Find("bias"));
}

// The users of the activation, the broadcasts and the constants are not
// restricted.
TEST_F(HipDnnFusionUtilsTest, MatchesEpilogueWithSharedOperandsAndResult) {
  std::optional<HipDnnConvEpilogue> epilogue =
      MatchEpilogue(absl::StrCat(kFeatureLastConv, R"(
      sum = f32[2,8,8,16] add(conv, bias_broadcast)
      relu = f32[2,8,8,16] maximum(sum, zeros)
      negate = f32[2,8,8,16] negate(relu)
      other = f32[2,8,8,16] add(bias_broadcast, zeros)
      ROOT tuple = (f32[2,8,8,16], f32[2,8,8,16], f32[2,8,8,16]) tuple(relu, negate, other)
    })"));
  ASSERT_TRUE(epilogue.has_value());
  EXPECT_EQ(epilogue->bias_add, Find("sum"));
  EXPECT_EQ(epilogue->activation, Find("relu"));
}

// A ReLU6 that is written as two instructions: hipDNN has no engine for a
// minimum, so only the ReLU belongs to the epilogue.
TEST_F(HipDnnFusionUtilsTest, MatchesOnlyTheFirstActivation) {
  std::optional<HipDnnConvEpilogue> epilogue =
      MatchEpilogue(absl::StrCat(kFeatureLastConv, R"(
      six = f32[] constant(6)
      sixes = f32[2,8,8,16] broadcast(six), dimensions={}
      relu = f32[2,8,8,16] maximum(conv, zeros)
      ROOT relu6 = f32[2,8,8,16] minimum(relu, sixes)
    })"));
  ASSERT_TRUE(epilogue.has_value());
  EXPECT_EQ(epilogue->activation, Find("relu"));
  EXPECT_FALSE(epilogue->clamp_bounds.has_value());
}

struct NoEpilogueCase {
  std::string name;
  // A complete module with one convolution.
  std::string hlo;
};

class NoHipDnnConvEpilogueTest : public HipDnnFusionUtilsTest,
                                 public WithParamInterface<NoEpilogueCase> {};

TEST_P(NoHipDnnConvEpilogueTest, Convolution) {
  EXPECT_FALSE(MatchEpilogue(GetParam().hlo).has_value());
}

std::string FeatureLast(absl::string_view epilogue) {
  return absl::StrCat(kFeatureLastConv, epilogue, "\n    }");
}

// A forward convolution with a batch of one, so that a tensor with one element
// can be broadcast along the batch dimension.
std::string BatchOfOne(absl::string_view epilogue) {
  return absl::StrCat(R"(
    HloModule m
    ENTRY e {
      input = f32[1,8,8,3] parameter(0)
      filter = f32[3,3,3,16] parameter(1)
      conv = f32[1,8,8,16] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, convolution_kind=fprop
      zero = f32[] constant(0)
      zeros = f32[1,8,8,16] broadcast(zero), dimensions={}
)",
                      epilogue, "\n    }");
}

const NoEpilogueCase kNoEpilogueCases[] = {
    // The convolution.
    {"ConvolutionWithoutKind", R"(
    HloModule m
    ENTRY e {
      input = f32[2,8,8,3] parameter(0)
      filter = f32[3,3,3,16] parameter(1)
      conv = f32[2,8,8,16] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f
      zero = f32[] constant(0)
      zeros = f32[2,8,8,16] broadcast(zero), dimensions={}
      ROOT relu = f32[2,8,8,16] maximum(conv, zeros)
    })"},
    {"BackwardInputConvolution", R"(
    HloModule m
    ENTRY e {
      output = f32[4,5,16,16] parameter(0)
      kernel = f32[5,3,7,7] parameter(1)
      conv = f32[4,3,16,16] convolution(output, kernel), window={size=7x7 pad=3_3x3_3}, dim_labels=bf01_io01->bf01, convolution_kind=dgrad
      zero = f32[] constant(0)
      zeros = f32[4,3,16,16] broadcast(zero), dimensions={}
      ROOT relu = f32[4,3,16,16] maximum(conv, zeros)
    })"},
    {"BackwardFilterConvolution", R"(
    HloModule m
    ENTRY e {
      activations = f32[8,120,256,256] parameter(0)
      gradients = f32[8,120,256,256] parameter(1)
      conv = f32[120,120,3,3] convolution(activations, gradients), window={size=256x256 pad=1_1x1_1}, dim_labels=fb01_io01->fb01, convolution_kind=wgrad
      zero = f32[] constant(0)
      zeros = f32[120,120,3,3] broadcast(zero), dimensions={}
      ROOT relu = f32[120,120,3,3] maximum(conv, zeros)
    })"},
    {"UnsupportedConvolution", R"(
    HloModule m
    ENTRY e {
      input = f64[2,8,8,3] parameter(0)
      filter = f64[3,3,3,16] parameter(1)
      conv = f64[2,8,8,16] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, convolution_kind=fprop
      zero = f64[] constant(0)
      zeros = f64[2,8,8,16] broadcast(zero), dimensions={}
      ROOT relu = f64[2,8,8,16] maximum(conv, zeros)
    })"},
    // No activation.
    {"ConvolutionUsedByOtherInstruction", FeatureLast(R"(
      ROOT tuple = (f32[2,8,8,16], f32[2,8,8,16]) tuple(conv, zeros))")},
    {"ConvolutionIsRoot", R"(
    HloModule m
    ENTRY e {
      input = f32[2,8,8,3] parameter(0)
      filter = f32[3,3,3,16] parameter(1)
      ROOT conv = f32[2,8,8,16] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, convolution_kind=fprop
    })"},
    {"BiasWithoutActivation", FeatureLast(R"(
      ROOT sum = f32[2,8,8,16] add(conv, bias_broadcast))")},
    {"BiasFollowedByOtherInstruction", FeatureLast(R"(
      sum = f32[2,8,8,16] add(conv, bias_broadcast)
      ROOT negate = f32[2,8,8,16] negate(sum))")},
    // The result of the convolution or of the bias addition is needed outside
    // the epilogue.
    {"ConvolutionHasTwoUsers", FeatureLast(R"(
      relu = f32[2,8,8,16] maximum(conv, zeros)
      ROOT tuple = (f32[2,8,8,16], f32[2,8,8,16]) tuple(relu, conv))")},
    {"ConvolutionUsedByBiasAndActivation", FeatureLast(R"(
      sum = f32[2,8,8,16] add(conv, bias_broadcast)
      relu = f32[2,8,8,16] maximum(conv, zeros)
      ROOT tuple = (f32[2,8,8,16], f32[2,8,8,16]) tuple(sum, relu))")},
    {"BiasAddHasTwoUsers", FeatureLast(R"(
      sum = f32[2,8,8,16] add(conv, bias_broadcast)
      relu = f32[2,8,8,16] maximum(sum, zeros)
      ROOT tuple = (f32[2,8,8,16], f32[2,8,8,16]) tuple(relu, sum))")},
    // The addition is not the addition of a bias.
    {"AddOfFullSizeOperand", FeatureLast(R"(
      other = f32[2,8,8,16] parameter(3)
      sum = f32[2,8,8,16] add(conv, other)
      ROOT relu = f32[2,8,8,16] maximum(sum, zeros))")},
    {"AddOfScalarConstant", FeatureLast(R"(
      one = f32[] constant(1)
      ones = f32[2,8,8,16] broadcast(one), dimensions={}
      sum = f32[2,8,8,16] add(conv, ones)
      ROOT relu = f32[2,8,8,16] maximum(sum, zeros))")},
    {"AddOfScalarParameter", FeatureLast(R"(
      scalar = f32[] parameter(3)
      scalars = f32[2,8,8,16] broadcast(scalar), dimensions={}
      sum = f32[2,8,8,16] add(conv, scalars)
      ROOT relu = f32[2,8,8,16] maximum(sum, zeros))")},
    {"AddOfBroadcastAlongSpatialDimension", FeatureLast(R"(
      row = f32[8] parameter(3)
      rows = f32[2,8,8,16] broadcast(row), dimensions={2}
      sum = f32[2,8,8,16] add(conv, rows)
      ROOT relu = f32[2,8,8,16] maximum(sum, zeros))")},
    {"AddOfBroadcastAlongBatchDimension", FeatureLast(R"(
      column = f32[2] parameter(3)
      columns = f32[2,8,8,16] broadcast(column), dimensions={0}
      sum = f32[2,8,8,16] add(conv, columns)
      ROOT relu = f32[2,8,8,16] maximum(sum, zeros))")},
    {"AddOfRankTwoBroadcast", FeatureLast(R"(
      matrix = f32[8,16] parameter(3)
      matrices = f32[2,8,8,16] broadcast(matrix), dimensions={2,3}
      sum = f32[2,8,8,16] add(conv, matrices)
      ROOT relu = f32[2,8,8,16] maximum(sum, zeros))")},
    {"AddOfBiasWithDegenerateDimension", BatchOfOne(R"(
      bias4 = f32[1,16] parameter(2)
      bias4_broadcast = f32[1,8,8,16] broadcast(bias4), dimensions={0,3}
      sum = f32[1,8,8,16] add(conv, bias4_broadcast)
      ROOT relu = f32[1,8,8,16] maximum(sum, zeros))")},
    {"AddOfConvolutionToItself", FeatureLast(R"(
      sum = f32[2,8,8,16] add(conv, conv)
      ROOT relu = f32[2,8,8,16] maximum(sum, zeros))")},
    {"SubtractionOfBias", FeatureLast(R"(
      difference = f32[2,8,8,16] subtract(conv, bias_broadcast)
      ROOT relu = f32[2,8,8,16] maximum(difference, zeros))")},
    {"TwoBiasAdditions", FeatureLast(R"(
      sum = f32[2,8,8,16] add(conv, bias_broadcast)
      sum2 = f32[2,8,8,16] add(sum, bias_broadcast)
      ROOT relu = f32[2,8,8,16] maximum(sum2, zeros))")},
    // The maximum is not a ReLU.
    {"MaximumWithNonZeroConstant", FeatureLast(R"(
      one = f32[] constant(1)
      ones = f32[2,8,8,16] broadcast(one), dimensions={}
      ROOT maximum = f32[2,8,8,16] maximum(conv, ones))")},
    {"MaximumWithNegativeZero", FeatureLast(R"(
      negative_zero = f32[] constant(-0.0)
      negative_zeros = f32[2,8,8,16] broadcast(negative_zero), dimensions={}
      ROOT maximum = f32[2,8,8,16] maximum(conv, negative_zeros))")},
    {"MaximumWithParameter", FeatureLast(R"(
      other = f32[2,8,8,16] parameter(3)
      ROOT maximum = f32[2,8,8,16] maximum(conv, other))")},
    {"MaximumWithScalarParameter", FeatureLast(R"(
      scalar = f32[] parameter(3)
      scalars = f32[2,8,8,16] broadcast(scalar), dimensions={}
      ROOT maximum = f32[2,8,8,16] maximum(conv, scalars))")},
    {"MaximumWithBias", FeatureLast(R"(
      ROOT maximum = f32[2,8,8,16] maximum(conv, bias_broadcast))")},
    {"MaximumWithZerosOfRankOne", BatchOfOne(R"(
      zero1 = f32[1] constant({0})
      zeros1 = f32[1,8,8,16] broadcast(zero1), dimensions={0}
      ROOT maximum = f32[1,8,8,16] maximum(conv, zeros1))")},
    {"MaximumWithZeroTensor", R"(
    HloModule m
    ENTRY e {
      input = f32[1,2,2,1] parameter(0)
      filter = f32[1,1,1,1] parameter(1)
      conv = f32[1,2,2,1] convolution(input, filter), window={size=1x1}, dim_labels=b01f_01io->b01f, convolution_kind=fprop
      zeros = f32[1,2,2,1] constant({ { { {0}, {0} }, { {0}, {0} } } })
      ROOT maximum = f32[1,2,2,1] maximum(conv, zeros)
    })"},
    {"MaximumOfConvolutionWithItself", FeatureLast(R"(
      ROOT maximum = f32[2,8,8,16] maximum(conv, conv))")},
    // The clamp cannot be expressed as a clipped ReLU.
    {"ClampWithUnorderedBounds", FeatureLast(R"(
      six = f32[] constant(6)
      ROOT clamp = f32[2,8,8,16] clamp(six, conv, zero))")},
    {"ClampWithParameterAsLowerBound", FeatureLast(R"(
      lower = f32[] parameter(3)
      six = f32[] constant(6)
      ROOT clamp = f32[2,8,8,16] clamp(lower, conv, six))")},
    {"ClampWithParameterAsUpperBound", FeatureLast(R"(
      upper = f32[] parameter(3)
      ROOT clamp = f32[2,8,8,16] clamp(zero, conv, upper))")},
    {"ClampWithTensorAsBound", FeatureLast(R"(
      upper = f32[2,8,8,16] parameter(3)
      ROOT clamp = f32[2,8,8,16] clamp(zeros, conv, upper))")},
    {"ClampWithBiasAsBound", FeatureLast(R"(
      ROOT clamp = f32[2,8,8,16] clamp(zeros, conv, bias_broadcast))")},
    {"ClampWithBoundOfRankOne", BatchOfOne(R"(
      six1 = f32[1] constant({6})
      sixes1 = f32[1,8,8,16] broadcast(six1), dimensions={0}
      ROOT clamp = f32[1,8,8,16] clamp(zeros, conv, sixes1))")},
    {"ClampWithNanLowerBound", FeatureLast(R"(
      lower = f32[] constant(nan)
      six = f32[] constant(6)
      ROOT clamp = f32[2,8,8,16] clamp(lower, conv, six))")},
    {"ClampWithNanUpperBound", FeatureLast(R"(
      upper = f32[] constant(nan)
      ROOT clamp = f32[2,8,8,16] clamp(zero, conv, upper))")},
    {"ClampWithInfiniteLowerBound", FeatureLast(R"(
      lower = f32[] constant(-inf)
      six = f32[] constant(6)
      ROOT clamp = f32[2,8,8,16] clamp(lower, conv, six))")},
    {"ClampWithInfiniteUpperBound", FeatureLast(R"(
      upper = f32[] constant(inf)
      ROOT clamp = f32[2,8,8,16] clamp(zero, conv, upper))")},
    {"ClampOfConstantByConvolution", FeatureLast(R"(
      six = f32[] constant(6)
      sixes = f32[2,8,8,16] broadcast(six), dimensions={}
      ROOT clamp = f32[2,8,8,16] clamp(conv, sixes, sixes))")},
    {"ClampWithConvolutionAsBounds", FeatureLast(R"(
      ROOT clamp = f32[2,8,8,16] clamp(conv, conv, conv))")},
    // Other activations.
    {"Minimum", FeatureLast(R"(
      six = f32[] constant(6)
      sixes = f32[2,8,8,16] broadcast(six), dimensions={}
      ROOT minimum = f32[2,8,8,16] minimum(conv, sixes))")},
    {"Tanh", FeatureLast(R"(
      ROOT tanh = f32[2,8,8,16] tanh(conv))")},
    {"Logistic", FeatureLast(R"(
      sum = f32[2,8,8,16] add(conv, bias_broadcast)
      ROOT logistic = f32[2,8,8,16] logistic(sum))")},
    {"LeakyRelu", FeatureLast(R"(
      alpha = f32[] constant(0.2)
      alphas = f32[2,8,8,16] broadcast(alpha), dimensions={}
      scaled = f32[2,8,8,16] multiply(conv, alphas)
      ROOT leaky_relu = f32[2,8,8,16] maximum(conv, scaled))")},
    {"Convert", FeatureLast(R"(
      ROOT convert = f16[2,8,8,16] convert(conv))")},
    {"Multiply", FeatureLast(R"(
      two = f32[] constant(2)
      twos = f32[2,8,8,16] broadcast(two), dimensions={}
      scaled = f32[2,8,8,16] multiply(conv, twos)
      ROOT relu = f32[2,8,8,16] maximum(scaled, zeros))")},
};

INSTANTIATE_TEST_SUITE_P(All, NoHipDnnConvEpilogueTest,
                         ValuesIn(kNoEpilogueCases),
                         [](const TestParamInfo<NoEpilogueCase>& info) {
                           return info.param.name;
                         });

}  // namespace
}  // namespace gpu
}  // namespace xla
