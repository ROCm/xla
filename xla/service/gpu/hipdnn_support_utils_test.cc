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

#include "xla/service/gpu/hipdnn_support_utils.h"

#include <memory>
#include <optional>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

se::GpuComputeCapability RocmDevice() {
  return se::GpuComputeCapability(se::RocmComputeCapability("gfx950"));
}

se::GpuComputeCapability CudaDevice() {
  return se::GpuComputeCapability(se::CudaComputeCapability(9, 0));
}

TEST(HipDnnEnabledTest, OffByDefault) {
  DebugOptions debug_options;
  EXPECT_FALSE(IsHipDnnEnabled(debug_options, RocmDevice()));
  EXPECT_FALSE(IsConvFusionEnabled(debug_options, RocmDevice()));
}

TEST(HipDnnEnabledTest, OnForRocmDevicesWithTheFlag) {
  DebugOptions debug_options;
  debug_options.set_xla_gpu_enable_hipdnn(true);
  EXPECT_TRUE(IsHipDnnEnabled(debug_options, RocmDevice()));
  EXPECT_TRUE(IsConvFusionEnabled(debug_options, RocmDevice()));
}

TEST(HipDnnEnabledTest, FlagHasNoEffectOnOtherDevices) {
  DebugOptions debug_options;
  debug_options.set_xla_gpu_enable_hipdnn(true);
  EXPECT_FALSE(IsHipDnnEnabled(debug_options, CudaDevice()));
  EXPECT_FALSE(IsConvFusionEnabled(debug_options, CudaDevice()));
  EXPECT_FALSE(IsHipDnnEnabled(debug_options, se::GpuComputeCapability()));
}

TEST(HipDnnEnabledTest, OffWithoutBinaryLibraries) {
  DebugOptions debug_options;
  debug_options.set_xla_gpu_enable_hipdnn(true);
  debug_options.set_xla_gpu_experimental_disable_binary_libraries(true);
  EXPECT_FALSE(IsHipDnnEnabled(debug_options, RocmDevice()));
  EXPECT_FALSE(IsConvFusionEnabled(debug_options, RocmDevice()));
}

TEST(HipDnnEnabledTest, ConvFusionFlagIsIndependentOfHipDnn) {
  DebugOptions debug_options;
  debug_options.set_xla_gpu_experimental_enable_conv_fusion(true);
  EXPECT_FALSE(IsHipDnnEnabled(debug_options, RocmDevice()));
  EXPECT_TRUE(IsConvFusionEnabled(debug_options, RocmDevice()));
  EXPECT_TRUE(IsConvFusionEnabled(debug_options, CudaDevice()));
}

class HipDnnConvSupportTest : public HloHardwareIndependentTestBase {
 protected:
  // Returns whether hipDNN supports the convolution `conv` of a module with
  // the given parameters and convolution.
  bool IsSupported(absl::string_view parameters, absl::string_view conv) {
    const std::string hlo =
        absl::StrCat("HloModule m\n\nENTRY e {\n", parameters,
                     "\n  ROOT conv = ", conv, "\n}\n");
    std::unique_ptr<VerifiedHloModule> module =
        ParseAndReturnVerifiedModule(hlo).value();
    return IsConvSupportedByHipDnn(
        *module->entry_computation()->root_instruction());
  }
};

TEST_F(HipDnnConvSupportTest, FloatingPointTypes) {
  for (absl::string_view type : {"f32", "f16", "bf16"}) {
    EXPECT_TRUE(IsSupported(
        absl::StrCat("  x = ", type, "[2,8,8,4] parameter(0)\n  w = ", type,
                     "[3,3,4,6] parameter(1)"),
        absl::StrCat(type,
                     "[2,6,6,6] convolution(x, w), window={size=3x3}, "
                     "dim_labels=b01f_01io->b01f")))
        << type;
  }
}

TEST_F(HipDnnConvSupportTest, OtherTypesAreLeftToMIOpen) {
  for (absl::string_view type : {"f64", "s8", "s32", "c64"}) {
    EXPECT_FALSE(IsSupported(
        absl::StrCat("  x = ", type, "[2,8,8,4] parameter(0)\n  w = ", type,
                     "[3,3,4,6] parameter(1)"),
        absl::StrCat(type,
                     "[2,6,6,6] convolution(x, w), window={size=3x3}, "
                     "dim_labels=b01f_01io->b01f")))
        << type;
  }
}

TEST_F(HipDnnConvSupportTest, MixedTypesAreLeftToMIOpen) {
  EXPECT_FALSE(IsSupported(
      "  x = f16[2,8,8,4] parameter(0)\n  w = f16[3,3,4,6] parameter(1)",
      "f32[2,6,6,6] convolution(x, w), window={size=3x3}, "
      "dim_labels=b01f_01io->b01f"));
}

TEST_F(HipDnnConvSupportTest, OneToThreeSpatialDimensions) {
  EXPECT_TRUE(IsSupported(
      "  x = f32[2,8,4] parameter(0)\n  w = f32[3,4,6] parameter(1)",
      "f32[2,6,6] convolution(x, w), window={size=3}, "
      "dim_labels=b0f_0io->b0f"));
  EXPECT_TRUE(IsSupported(
      "  x = f32[2,8,8,8,4] parameter(0)\n  w = f32[3,3,3,4,6] parameter(1)",
      "f32[2,6,6,6,6] convolution(x, w), window={size=3x3x3}, "
      "dim_labels=b012f_012io->b012f"));
}

TEST_F(HipDnnConvSupportTest, OtherRanksAreLeftToMIOpen) {
  // No spatial dimension.
  EXPECT_FALSE(
      IsSupported("  x = f32[2,4] parameter(0)\n  w = f32[4,6] parameter(1)",
                  "f32[2,6] convolution(x, w), dim_labels=bf_io->bf"));
  // Four spatial dimensions.
  EXPECT_FALSE(
      IsSupported("  x = f32[2,4,4,4,4,4] parameter(0)\n"
                  "  w = f32[2,2,2,2,4,6] parameter(1)",
                  "f32[2,3,3,3,3,6] convolution(x, w), window={size=2x2x2x2}, "
                  "dim_labels=b0123f_0123io->b0123f"));
}

TEST_F(HipDnnConvSupportTest, ReversedWindowsAreLeftToMIOpen) {
  EXPECT_FALSE(IsSupported(
      "  x = f32[2,8,8,4] parameter(0)\n  w = f32[3,3,4,6] parameter(1)",
      "f32[2,6,6,6] convolution(x, w), window={size=3x3 rhs_reversal=1x1}, "
      "dim_labels=b01f_01io->b01f"));
}

TEST_F(HipDnnConvSupportTest, EmptyConvolutionsAreLeftToMIOpen) {
  EXPECT_FALSE(IsSupported(
      "  x = f32[0,8,8,4] parameter(0)\n  w = f32[3,3,4,6] parameter(1)",
      "f32[0,6,6,6] convolution(x, w), window={size=3x3}, "
      "dim_labels=b01f_01io->b01f"));
}

TEST_F(HipDnnConvSupportTest, StridesDilationsPaddingAndGroups) {
  EXPECT_TRUE(IsSupported(
      "  x = f32[2,9,9,4] parameter(0)\n  w = f32[3,3,2,6] parameter(1)",
      "f32[2,3,3,6] convolution(x, w), "
      "window={size=3x3 stride=2x2 pad=1_0x0_1 rhs_dilate=2x2}, "
      "dim_labels=b01f_01io->b01f, feature_group_count=2"));
}

TEST_F(HipDnnConvSupportTest, OnlyConvolutions) {
  std::unique_ptr<VerifiedHloModule> module = ParseAndReturnVerifiedModule(R"(
    HloModule m

    ENTRY e {
      x = f32[2,2] parameter(0)
      ROOT add = f32[2,2] add(x, x)
    })")
                                                  .value();
  EXPECT_FALSE(IsConvSupportedByHipDnn(
      *module->entry_computation()->root_instruction()));
}

// What hipDNN runs in one graph with a forward convolution.
class HipDnnConvEpilogueTest : public HloHardwareIndependentTestBase {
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

TEST_F(HipDnnConvEpilogueTest, MatchesRelu) {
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

TEST_F(HipDnnConvEpilogueTest, MatchesReluWithZerosAsFirstOperand) {
  std::optional<HipDnnConvEpilogue> epilogue =
      MatchEpilogue(absl::StrCat(kFeatureLastConv, R"(
      ROOT relu = f32[2,8,8,16] maximum(zeros, conv)
    })"));
  ASSERT_TRUE(epilogue.has_value());
  EXPECT_EQ(epilogue->bias_add, nullptr);
  EXPECT_EQ(epilogue->activation, Find("relu"));
  EXPECT_FALSE(epilogue->clamp_bounds.has_value());
}

TEST_F(HipDnnConvEpilogueTest, MatchesBiasAndRelu) {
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

TEST_F(HipDnnConvEpilogueTest, MatchesBiasAsFirstOperandOfAdd) {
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

TEST_F(HipDnnConvEpilogueTest, MatchesBiasOnFirstFeatureDimension) {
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

TEST_F(HipDnnConvEpilogueTest, MatchesClampWithScalarBounds) {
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

TEST_F(HipDnnConvEpilogueTest, MatchesBiasAndClampWithBroadcastBounds) {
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

TEST_F(HipDnnConvEpilogueTest, MatchesClampWithOneBroadcastBound) {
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

TEST_F(HipDnnConvEpilogueTest, MatchesClampWithEqualBounds) {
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

TEST_F(HipDnnConvEpilogueTest, MatchesClampWithNegativeBounds) {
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

TEST_F(HipDnnConvEpilogueTest, MatchesHalfPrecisionEpilogues) {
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

TEST_F(HipDnnConvEpilogueTest, MatchesEpilogueOfOneDimensionalConvolution) {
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

TEST_F(HipDnnConvEpilogueTest, MatchesEpilogueOfThreeDimensionalConvolution) {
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

TEST_F(HipDnnConvEpilogueTest, MatchesEpilogueOfGroupedConvolution) {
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
TEST_F(HipDnnConvEpilogueTest, MatchesAnyRankOneBias) {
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
TEST_F(HipDnnConvEpilogueTest, MatchesEpilogueWithSharedOperandsAndResult) {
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
TEST_F(HipDnnConvEpilogueTest, MatchesOnlyTheFirstActivation) {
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

class NoHipDnnConvEpilogueTest
    : public HipDnnConvEpilogueTest,
      public ::testing::WithParamInterface<NoEpilogueCase> {};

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

INSTANTIATE_TEST_SUITE_P(
    All, NoHipDnnConvEpilogueTest, ::testing::ValuesIn(kNoEpilogueCases),
    [](const ::testing::TestParamInfo<NoEpilogueCase>& info) {
      return info.param.name;
    });

// A fusion of the convolution with its epilogue gets the broadcast of the bias
// and the addition of it, the constants of the activation with their
// broadcasts, and the activation, each after its operands. The bias is a
// parameter of the fusion.
TEST_F(HipDnnConvEpilogueTest, FusedInstructionsOfBiasAndRelu) {
  std::optional<HipDnnConvEpilogue> epilogue =
      MatchEpilogue(absl::StrCat(kFeatureLastConv, R"(
      sum = f32[2,8,8,16] add(conv, bias_broadcast)
      ROOT relu = f32[2,8,8,16] maximum(sum, zeros)
    })"));
  ASSERT_TRUE(epilogue.has_value());
  EXPECT_THAT(
      epilogue->FusedInstructions(),
      ::testing::ElementsAre(Find("bias_broadcast"), Find("sum"), Find("zero"),
                             Find("zeros"), Find("relu")));
}

TEST_F(HipDnnConvEpilogueTest, FusedInstructionsOfRelu) {
  std::optional<HipDnnConvEpilogue> epilogue =
      MatchEpilogue(absl::StrCat(kFeatureLastConv, R"(
      ROOT relu = f32[2,8,8,16] maximum(zeros, conv)
    })"));
  ASSERT_TRUE(epilogue.has_value());
  EXPECT_THAT(
      epilogue->FusedInstructions(),
      ::testing::ElementsAre(Find("zero"), Find("zeros"), Find("relu")));
}

TEST_F(HipDnnConvEpilogueTest, FusedInstructionsOfClamp) {
  std::optional<HipDnnConvEpilogue> epilogue =
      MatchEpilogue(absl::StrCat(kFeatureLastConv, R"(
      six = f32[] constant(6)
      sixes = f32[2,8,8,16] broadcast(six), dimensions={}
      ROOT relu6 = f32[2,8,8,16] clamp(zero, conv, sixes)
    })"));
  ASSERT_TRUE(epilogue.has_value());
  EXPECT_THAT(epilogue->FusedInstructions(),
              ::testing::ElementsAre(Find("zero"), Find("six"), Find("sixes"),
                                     Find("relu6")));
}

// A constant that is both bounds of a clamp is fused once.
TEST_F(HipDnnConvEpilogueTest, FusedInstructionsOfClampWithEqualBounds) {
  std::optional<HipDnnConvEpilogue> epilogue =
      MatchEpilogue(absl::StrCat(kFeatureLastConv, R"(
      bound = f32[] constant(0.75)
      bounds = f32[2,8,8,16] broadcast(bound), dimensions={}
      ROOT clamp = f32[2,8,8,16] clamp(bound, conv, bounds)
    })"));
  ASSERT_TRUE(epilogue.has_value());
  EXPECT_THAT(
      epilogue->FusedInstructions(),
      ::testing::ElementsAre(Find("bound"), Find("bounds"), Find("clamp")));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
