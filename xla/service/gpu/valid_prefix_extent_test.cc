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

#include "xla/service/gpu/valid_prefix_extent.h"

#include <memory>
#include <optional>

#include <gtest/gtest.h>
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/test.h"

namespace xla::gpu {
namespace {

class ValidPrefixExtentTest : public HloHardwareIndependentTestBase {
 protected:
  // Returns the valid prefix of the fusion at the root of the entry
  // computation of `hlo`.
  std::optional<ValidPrefixExtent> ExtentOfRootFusion(absl::string_view hlo) {
    module_ = ParseAndReturnVerifiedModule(hlo).value();
    return GetValidPrefixExtent(
        *module_->entry_computation()->root_instruction());
  }

  std::unique_ptr<HloModule> module_;
};

constexpr absl::string_view kRootMarkerHlo = R"hlo(
HloModule RootMarker

fused_computation {
  x = f32[8,4] parameter(0)
  n = s32[] parameter(1)
  exp = f32[8,4] exponential(x)
  ROOT bounded = f32[8,4] custom-call(exp, n),
    custom_call_target="xla.valid_prefix"
}

ENTRY main {
  x = f32[8,4] parameter(0)
  n = s32[] parameter(1)
  ROOT fusion = f32[8,4] fusion(x, n), kind=kLoop,
    calls=fused_computation
}
)hlo";

TEST_F(ValidPrefixExtentTest, RootMarkerSurvivesCloneAndSerialization) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kRootMarkerHlo));

  auto verify = [](const HloModule& candidate) {
    std::optional<ValidPrefixExtent> extent = GetValidPrefixExtent(
        *candidate.entry_computation()->root_instruction());
    ASSERT_TRUE(extent.has_value());
    EXPECT_EQ(extent->operand_index, 1);
    EXPECT_EQ(extent->capacity, 8);
  };

  verify(*module);
  verify(*module->Clone("clone"));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> roundtrip,
      HloModule::CreateFromProto(module->ToProto(), module->config()));
  verify(*roundtrip);
}

TEST_F(ValidPrefixExtentTest, FollowsOperandDeduplication) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule Deduplicated

fused_computation {
  x = f32[8,4] parameter(0)
  duplicate_x = f32[8,4] parameter(1)
  n = s32[] parameter(2)
  sum = f32[8,4] add(x, duplicate_x)
  ROOT bounded = f32[8,4] custom-call(sum, n),
    custom_call_target="xla.valid_prefix"
}

ENTRY main {
  x = f32[8,4] parameter(0)
  n = s32[] parameter(1)
  ROOT fusion = f32[8,4] fusion(x, x, n), kind=kLoop,
    calls=fused_computation
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  auto* fusion = Cast<HloFusionInstruction>(
      module->entry_computation()->root_instruction());

  std::optional<ValidPrefixExtent> before = GetValidPrefixExtent(*fusion);
  ASSERT_TRUE(before.has_value());
  EXPECT_EQ(before->operand_index, 2);

  ASSERT_OK(fusion->DeduplicateFusionOperands());
  ASSERT_EQ(fusion->operand_count(), 2);
  std::optional<ValidPrefixExtent> after = GetValidPrefixExtent(*fusion);
  ASSERT_TRUE(after.has_value());
  EXPECT_EQ(after->operand_index, 1);
  EXPECT_EQ(fusion->operand(after->operand_index),
            module->entry_computation()->parameter_instruction(1));
}

TEST_F(ValidPrefixExtentTest, TupleRootOfMarkersWithOneCount) {
  std::optional<ValidPrefixExtent> extent = ExtentOfRootFusion(R"hlo(
HloModule TupleRoot

fused_computation {
  x = f32[8,4] parameter(0)
  n = s32[] parameter(1)
  exp = f32[8,4] exponential(x)
  neg = f32[8,4] negate(exp)
  bounded_exp = f32[8,4] custom-call(exp, n),
    custom_call_target="xla.valid_prefix"
  bounded_neg = f32[8,4] custom-call(neg, n),
    custom_call_target="xla.valid_prefix"
  ROOT result = (f32[8,4], f32[8,4]) tuple(bounded_exp, bounded_neg)
}

ENTRY main {
  x = f32[8,4] parameter(0)
  n = s32[] parameter(1)
  ROOT fusion = (f32[8,4], f32[8,4]) fusion(x, n), kind=kLoop,
    calls=fused_computation
}
)hlo");
  ASSERT_TRUE(extent.has_value());
  EXPECT_EQ(extent->operand_index, 1);
  EXPECT_EQ(extent->capacity, 8);
}

TEST_F(ValidPrefixExtentTest, TupleRootWithAnUnmarkedElementHasNoExtent) {
  EXPECT_FALSE(ExtentOfRootFusion(R"hlo(
HloModule TupleRootUnmarked

fused_computation {
  x = f32[8,4] parameter(0)
  n = s32[] parameter(1)
  exp = f32[8,4] exponential(x)
  neg = f32[8,4] negate(exp)
  bounded_exp = f32[8,4] custom-call(exp, n),
    custom_call_target="xla.valid_prefix"
  ROOT result = (f32[8,4], f32[8,4]) tuple(bounded_exp, neg)
}

ENTRY main {
  x = f32[8,4] parameter(0)
  n = s32[] parameter(1)
  ROOT fusion = (f32[8,4], f32[8,4]) fusion(x, n), kind=kLoop,
    calls=fused_computation
}
)hlo")
                   .has_value());
}

TEST_F(ValidPrefixExtentTest, TupleRootWithTwoCountsHasNoExtent) {
  EXPECT_FALSE(ExtentOfRootFusion(R"hlo(
HloModule TupleRootTwoCounts

fused_computation {
  x = f32[8,4] parameter(0)
  n = s32[] parameter(1)
  m = s32[] parameter(2)
  exp = f32[8,4] exponential(x)
  neg = f32[8,4] negate(exp)
  bounded_exp = f32[8,4] custom-call(exp, n),
    custom_call_target="xla.valid_prefix"
  bounded_neg = f32[8,4] custom-call(neg, m),
    custom_call_target="xla.valid_prefix"
  ROOT result = (f32[8,4], f32[8,4]) tuple(bounded_exp, bounded_neg)
}

ENTRY main {
  x = f32[8,4] parameter(0)
  n = s32[] parameter(1)
  m = s32[] parameter(2)
  ROOT fusion = (f32[8,4], f32[8,4]) fusion(x, n, m), kind=kLoop,
    calls=fused_computation
}
)hlo")
                   .has_value());
}

TEST_F(ValidPrefixExtentTest, TupleRootWithDifferentDimensionsHasNoExtent) {
  EXPECT_FALSE(ExtentOfRootFusion(R"hlo(
HloModule TupleRootDifferentDimensions

fused_computation {
  x = f32[8,4] parameter(0)
  y = f32[8] parameter(1)
  n = s32[] parameter(2)
  bounded_x = f32[8,4] custom-call(x, n),
    custom_call_target="xla.valid_prefix"
  bounded_y = f32[8] custom-call(y, n),
    custom_call_target="xla.valid_prefix"
  ROOT result = (f32[8,4], f32[8]) tuple(bounded_x, bounded_y)
}

ENTRY main {
  x = f32[8,4] parameter(0)
  y = f32[8] parameter(1)
  n = s32[] parameter(2)
  ROOT fusion = (f32[8,4], f32[8]) fusion(x, y, n), kind=kLoop,
    calls=fused_computation
}
)hlo")
                   .has_value());
}

// A marker below the root says nothing about the fusion result. In
// particular, the rows of a `select` that takes its on-false operand are
// defined by that operand, whatever a marker says about the on-true operand.
TEST_F(ValidPrefixExtentTest, MarkerBelowSelectDoesNotBoundTheFusion) {
  EXPECT_FALSE(ExtentOfRootFusion(R"hlo(
HloModule MarkerBelowSelect

fused_computation {
  x = f32[8,4] parameter(0)
  n = s32[] parameter(1)
  init = f32[] parameter(2)
  bounded = f32[8,4] custom-call(x, n),
    custom_call_target="xla.valid_prefix"
  act = f32[8,4] logistic(bounded)
  rows = s32[8,4] iota(), iota_dimension=0
  broadcast_n = s32[8,4] broadcast(n), dimensions={}
  is_live = pred[8,4] compare(rows, broadcast_n), direction=LT
  fill = f32[8,4] broadcast(init), dimensions={}
  ROOT result = f32[8,4] select(is_live, act, fill)
}

ENTRY main {
  x = f32[8,4] parameter(0)
  n = s32[] parameter(1)
  init = f32[] parameter(2)
  ROOT fusion = f32[8,4] fusion(x, n, init), kind=kLoop,
    calls=fused_computation
}
)hlo")
                   .has_value());
}

TEST_F(ValidPrefixExtentTest, MarkerBelowElementwiseRootDoesNotBound) {
  EXPECT_FALSE(ExtentOfRootFusion(R"hlo(
HloModule MarkerBelowRoot

fused_computation {
  x = f32[8,4] parameter(0)
  n = s32[] parameter(1)
  bounded = f32[8,4] custom-call(x, n),
    custom_call_target="xla.valid_prefix"
  ROOT result = f32[8,4] exponential(bounded)
}

ENTRY main {
  x = f32[8,4] parameter(0)
  n = s32[] parameter(1)
  ROOT fusion = f32[8,4] fusion(x, n), kind=kLoop,
    calls=fused_computation
}
)hlo")
                   .has_value());
}

TEST_F(ValidPrefixExtentTest, CountComputedInsideTheFusionDoesNotBound) {
  EXPECT_FALSE(ExtentOfRootFusion(R"hlo(
HloModule ComputedCount

fused_computation {
  x = f32[8,4] parameter(0)
  n = s32[] parameter(1)
  one = s32[] constant(1)
  computed_n = s32[] add(n, one)
  ROOT result = f32[8,4] custom-call(x, computed_n),
    custom_call_target="xla.valid_prefix"
}

ENTRY main {
  x = f32[8,4] parameter(0)
  n = s32[] parameter(1)
  ROOT fusion = f32[8,4] fusion(x, n), kind=kLoop,
    calls=fused_computation
}
)hlo")
                   .has_value());
}

TEST_F(ValidPrefixExtentTest, CountThatIsNotS32DoesNotBound) {
  EXPECT_FALSE(ExtentOfRootFusion(R"hlo(
HloModule S64Count

fused_computation {
  x = f32[8,4] parameter(0)
  n = s64[] parameter(1)
  ROOT result = f32[8,4] custom-call(x, n),
    custom_call_target="xla.valid_prefix"
}

ENTRY main {
  x = f32[8,4] parameter(0)
  n = s64[] parameter(1)
  ROOT fusion = f32[8,4] fusion(x, n), kind=kLoop,
    calls=fused_computation
}
)hlo")
                   .has_value());
}

TEST_F(ValidPrefixExtentTest, FusionWithoutMarkerHasNoExtent) {
  EXPECT_FALSE(ExtentOfRootFusion(R"hlo(
HloModule NoMarker

fused_computation {
  x = f32[8,4] parameter(0)
  ROOT result = f32[8,4] negate(x)
}

ENTRY main {
  x = f32[8,4] parameter(0)
  ROOT fusion = f32[8,4] fusion(x), kind=kLoop, calls=fused_computation
}
)hlo")
                   .has_value());
}

}  // namespace
}  // namespace xla::gpu
