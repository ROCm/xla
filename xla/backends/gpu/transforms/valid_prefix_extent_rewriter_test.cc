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

#include "xla/backends/gpu/transforms/valid_prefix_extent_rewriter.h"

#include <memory>
#include <optional>
#include <string>

#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/test.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/service/gpu/gpu_device_info_for_tests.h"
#include "xla/service/gpu/valid_prefix_extent.h"
#include "xla/stream_executor/device_description.h"

namespace xla {
namespace gpu {
namespace {

// Computations that the test modules share. Every fusion has a computation of
// its own, so these are only the ones called by `reduce`.
constexpr absl::string_view kSharedComputations = R"(
add_s32 {
  lhs = s32[] parameter(0)
  rhs = s32[] parameter(1)
  ROOT sum = s32[] add(lhs, rhs)
}

add_f32 {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT sum = f32[] add(lhs, rhs)
}
)";

// Backend configs of grouped GEMMs, written `$ROWS` etc. in the test modules.
//
// The ragged dimension is dimension 0 of the first operand and is neither
// contracted nor batched: [N, K] x [G, K, M] -> [N, M].
constexpr absl::string_view kRowsConfig =
    R"({"grouped_gemm_backend_config":{"ragged_dot_dimension_numbers":{)"
    R"("dot_dimension_numbers":{"lhs_contracting_dimensions":["1"],)"
    R"("rhs_contracting_dimensions":["1"]},"lhs_ragged_dimensions":["0"],)"
    R"("rhs_group_dimensions":["0"]}}})";
// The ragged dimension is dimension 0 of both operands and is contracted:
// [N, K] x [N, M] -> [G, K, M].
constexpr absl::string_view kContractedConfig =
    R"({"grouped_gemm_backend_config":{"ragged_dot_dimension_numbers":{)"
    R"("dot_dimension_numbers":{"lhs_contracting_dimensions":["0"],)"
    R"("rhs_contracting_dimensions":["0"]},"lhs_ragged_dimensions":["0"]}}})";
// The ragged dimension is dimension 1 of the first operand.
constexpr absl::string_view kRaggedDimension1Config =
    R"({"grouped_gemm_backend_config":{"ragged_dot_dimension_numbers":{)"
    R"("dot_dimension_numbers":{"lhs_contracting_dimensions":["0"],)"
    R"("rhs_contracting_dimensions":["1"]},"lhs_ragged_dimensions":["1"],)"
    R"("rhs_group_dimensions":["0"]}}})";

class ValidPrefixExtentRewriterTest : public HloHardwareIndependentTestBase {
 protected:
  // Parses `hlo` (the computations of a module, without its header) and runs
  // the pass on it.
  void Rewrite(absl::string_view hlo) {
    std::string text =
        absl::StrCat("HloModule test\n", kSharedComputations, hlo);
    text = absl::StrReplaceAll(
        text, {{"$ROWS", kRowsConfig},
               {"$CONTRACTED", kContractedConfig},
               {"$RAGGED_DIMENSION_1", kRaggedDimension1Config}});
    ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(text));
    ValidPrefixExtentRewriter rewriter(device_info_);
    ASSERT_OK_AND_ASSIGN(changed_, RunHloPass(&rewriter, module_.get()));
    module_->VerifyOrAddFailure("after ValidPrefixExtentRewriter");
  }

  // Returns the instruction named `name` outside the fused computations.
  // The fused computations reuse the names of the instructions they are
  // called from, and the parser then appends ".<number>" to the later one, so
  // that suffix is ignored.
  const HloInstruction* Find(absl::string_view name) {
    for (const HloComputation* computation :
         module_->MakeNonfusionComputations()) {
      for (const HloInstruction* instruction : computation->instructions()) {
        absl::string_view found = instruction->name();
        if (found == name) {
          return instruction;
        }
        if (absl::ConsumePrefix(&found, name) &&
            absl::ConsumePrefix(&found, ".") && !found.empty() &&
            absl::c_all_of(found, absl::ascii_isdigit)) {
          return instruction;
        }
      }
    }
    return nullptr;
  }

  // Returns the instruction that holds the count by which the fusion `name`
  // is bounded, or nullptr if the fusion computes all rows.
  const HloInstruction* CountOf(absl::string_view name) {
    const HloInstruction* fusion = Find(name);
    EXPECT_NE(fusion, nullptr) << name;
    if (fusion == nullptr) {
      return nullptr;
    }
    std::optional<ValidPrefixExtent> extent = GetValidPrefixExtent(*fusion);
    return extent.has_value() ? fusion->operand(extent->operand_index)
                              : nullptr;
  }

  int CountMarkers() {
    int count = 0;
    for (const HloComputation* computation : module_->computations()) {
      for (const HloInstruction* instruction : computation->instructions()) {
        count += instruction->IsCustomCall(kValidPrefixCallTarget);
      }
    }
    return count;
  }

  // True if `instruction` is the sum of the instruction named `sizes` that
  // the pass creates.
  bool IsCreatedSumOf(const HloInstruction* instruction,
                      absl::string_view sizes) {
    return instruction != nullptr &&
           instruction->opcode() == HloOpcode::kReduce &&
           instruction->operand(0) == Find(sizes);
  }

  se::DeviceDescription device_info_ = TestGpuDeviceInfo::RTXA6000DeviceInfo();
  std::unique_ptr<VerifiedHloModule> module_;
  bool changed_ = false;
};

// ---------------------------------------------------------------------------
// Readers that read a prefix.
// ---------------------------------------------------------------------------

TEST_F(ValidPrefixExtentRewriterTest, GroupedGemmRowOperandBoundsItsProducer) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  w = f32[4,16,32] parameter(1)
  sizes = s32[4] parameter(2)
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  ROOT gemm = (f32[64,32], s8[16]) custom-call(act, w, sizes),
    custom_call_target="__cublas$lt$groupedMatmul", backend_config=$ROWS
}
)");
  EXPECT_TRUE(changed_);
  // The computation had no sum of the group sizes, so the pass created it.
  EXPECT_TRUE(IsCreatedSumOf(CountOf("act"), "sizes"));
  const HloInstruction* root = Find("act")->fused_expression_root();
  EXPECT_TRUE(root->IsCustomCall(kValidPrefixCallTarget));
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kExp);
}

TEST_F(ValidPrefixExtentRewriterTest, ReusesAnExistingSumOfTheGroupSizes) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

fused_sum {
  sizes = s32[4] parameter(0)
  zero = s32[] constant(0)
  ROOT sum = s32[] reduce(sizes, zero), dimensions={0}, to_apply=add_s32
}

ENTRY main {
  x = f32[64,16] parameter(0)
  w = f32[4,16,32] parameter(1)
  sizes = s32[4] parameter(2)
  n = s32[] fusion(sizes), kind=kInput, calls=fused_sum
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  gemm = (f32[64,32], s8[16]) custom-call(act, w, sizes),
    custom_call_target="__cublas$lt$groupedMatmul", backend_config=$ROWS
  ROOT result = ((f32[64,32], s8[16]), s32[]) tuple(gemm, n)
}
)");
  EXPECT_EQ(CountOf("act"), Find("n"));
  for (const HloInstruction* instruction :
       module_->entry_computation()->instructions()) {
    EXPECT_NE(instruction->opcode(), HloOpcode::kReduce);
  }
}

TEST_F(ValidPrefixExtentRewriterTest,
       BothOperandsAreRowOperandsWhenTheRaggedDimensionIsContracted) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

fused_neg {
  g = f32[64,32] parameter(0)
  ROOT neg = f32[64,32] negate(g)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  g = f32[64,32] parameter(1)
  sizes = s32[4] parameter(2)
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  grad = f32[64,32] fusion(g), kind=kLoop, calls=fused_neg
  ROOT gemm = (f32[4,16,32], s8[16]) custom-call(act, grad, sizes),
    custom_call_target="__cublas$lt$groupedMatmul", backend_config=$CONTRACTED
}
)");
  EXPECT_TRUE(IsCreatedSumOf(CountOf("act"), "sizes"));
  EXPECT_EQ(CountOf("grad"), CountOf("act"));
}

TEST_F(ValidPrefixExtentRewriterTest, LivenessMaskBoundsItsOnTrueOperand) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

fused_mask {
  x = f32[64,16] parameter(0)
  n = s32[] parameter(1)
  rows = s32[64] iota(), iota_dimension=0
  broadcast_n = s32[64] broadcast(n), dimensions={}
  is_live = pred[64] compare(rows, broadcast_n), direction=LT
  mask = pred[64,16] broadcast(is_live), dimensions={0}
  twice = f32[64,16] add(x, x)
  zero = f32[] constant(0)
  zeros = f32[64,16] broadcast(zero), dimensions={}
  ROOT masked = f32[64,16] select(mask, twice, zeros)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  n = s32[] parameter(1)
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  ROOT masked = f32[64,16] fusion(act, n), kind=kLoop, calls=fused_mask
}
)");
  EXPECT_EQ(CountOf("act"), Find("n"));
  // The reader's own result is read in full by the caller.
  EXPECT_EQ(CountOf("masked"), nullptr);
}

TEST_F(ValidPrefixExtentRewriterTest, MaskWrittenAsCountGreaterThanRow) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

fused_mask {
  x = f32[64,16] parameter(0)
  n = s32[] parameter(1)
  rows = s32[64,16] iota(), iota_dimension=0
  broadcast_n = s32[64,16] broadcast(n), dimensions={}
  is_live = pred[64,16] compare(broadcast_n, rows), direction=GT
  zero = f32[] constant(0)
  zeros = f32[64,16] broadcast(zero), dimensions={}
  ROOT masked = f32[64,16] select(is_live, x, zeros)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  n = s32[] parameter(1)
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  ROOT masked = f32[64,16] fusion(act, n), kind=kLoop, calls=fused_mask
}
)");
  EXPECT_EQ(CountOf("act"), Find("n"));
}

TEST_F(ValidPrefixExtentRewriterTest,
       MaskAndGroupedGemmAgreeWhenTheCountIsTheSumOfTheSameGroupSizes) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

fused_sum {
  sizes = s32[4] parameter(0)
  zero = s32[] constant(0)
  ROOT sum = s32[] reduce(sizes, zero), dimensions={0}, to_apply=add_s32
}

fused_mask {
  x = f32[64,16] parameter(0)
  n = s32[] parameter(1)
  rows = s32[64,16] iota(), iota_dimension=0
  broadcast_n = s32[64,16] broadcast(n), dimensions={}
  is_live = pred[64,16] compare(rows, broadcast_n), direction=LT
  zero = f32[] constant(0)
  zeros = f32[64,16] broadcast(zero), dimensions={}
  ROOT masked = f32[64,16] select(is_live, x, zeros)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  w = f32[4,16,32] parameter(1)
  sizes = s32[4] parameter(2)
  n = s32[] fusion(sizes), kind=kInput, calls=fused_sum
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  masked = f32[64,16] fusion(act, n), kind=kLoop, calls=fused_mask
  gemm = (f32[64,32], s8[16]) custom-call(act, w, sizes),
    custom_call_target="__cublas$lt$groupedMatmul", backend_config=$ROWS
  ROOT result = (f32[64,16], (f32[64,32], s8[16])) tuple(masked, gemm)
}
)");
  EXPECT_EQ(CountOf("act"), Find("n"));
}

// F1 -> F2 -> grouped GEMM: F2 is bounded because of the GEMM, and F1 because
// F2, once bounded, computes only the rows below the same count.
TEST_F(ValidPrefixExtentRewriterTest, BoundedReaderBoundsItsProducer) {
  Rewrite(R"(
fused_bias {
  x = f32[64,16] parameter(0)
  bias = f32[16] parameter(1)
  broadcast_bias = f32[64,16] broadcast(bias), dimensions={1}
  ROOT biased = f32[64,16] add(x, broadcast_bias)
}

fused_silu {
  x = f32[64,16] parameter(0)
  gate = f32[64,16] logistic(x)
  ROOT silu = f32[64,16] multiply(x, gate)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  bias = f32[16] parameter(1)
  w = f32[4,16,32] parameter(2)
  sizes = s32[4] parameter(3)
  biased = f32[64,16] fusion(x, bias), kind=kLoop, calls=fused_bias
  act = f32[64,16] fusion(biased), kind=kLoop, calls=fused_silu
  ROOT gemm = (f32[64,32], s8[16]) custom-call(act, w, sizes),
    custom_call_target="__cublas$lt$groupedMatmul", backend_config=$ROWS
}
)");
  EXPECT_TRUE(IsCreatedSumOf(CountOf("act"), "sizes"));
  EXPECT_EQ(CountOf("biased"), CountOf("act"));
}

TEST_F(ValidPrefixExtentRewriterTest, MultiOutputFusionIsBoundedAsAWhole) {
  Rewrite(R"(
fused_pair {
  x = f32[64,16] parameter(0)
  exp = f32[64,16] exponential(x)
  neg = f32[64,16] negate(exp)
  ROOT pair = (f32[64,16], f32[64,16]) tuple(exp, neg)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  w = f32[4,16,32] parameter(1)
  sizes = s32[4] parameter(2)
  pair = (f32[64,16], f32[64,16]) fusion(x), kind=kLoop, calls=fused_pair
  first = f32[64,16] get-tuple-element(pair), index=0
  second = f32[64,16] get-tuple-element(pair), index=1
  gemm0 = (f32[64,32], s8[16]) custom-call(first, w, sizes),
    custom_call_target="__cublas$lt$groupedMatmul", backend_config=$ROWS
  gemm1 = (f32[64,32], s8[16]) custom-call(second, w, sizes),
    custom_call_target="__cublas$lt$groupedMatmul", backend_config=$ROWS
  ROOT result = ((f32[64,32], s8[16]), (f32[64,32], s8[16]))
    tuple(gemm0, gemm1)
}
)");
  EXPECT_TRUE(IsCreatedSumOf(CountOf("pair"), "sizes"));
  const HloInstruction* root = Find("pair")->fused_expression_root();
  ASSERT_EQ(root->opcode(), HloOpcode::kTuple);
  EXPECT_TRUE(root->operand(0)->IsCustomCall(kValidPrefixCallTarget));
  EXPECT_TRUE(root->operand(1)->IsCustomCall(kValidPrefixCallTarget));
}

TEST_F(ValidPrefixExtentRewriterTest,
       MultiOutputFusionWithOneResultReadInFullIsNotBounded) {
  Rewrite(R"(
fused_pair {
  x = f32[64,16] parameter(0)
  exp = f32[64,16] exponential(x)
  neg = f32[64,16] negate(exp)
  ROOT pair = (f32[64,16], f32[64,16]) tuple(exp, neg)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  w = f32[4,16,32] parameter(1)
  sizes = s32[4] parameter(2)
  pair = (f32[64,16], f32[64,16]) fusion(x), kind=kLoop, calls=fused_pair
  first = f32[64,16] get-tuple-element(pair), index=0
  second = f32[64,16] get-tuple-element(pair), index=1
  gemm = (f32[64,32], s8[16]) custom-call(first, w, sizes),
    custom_call_target="__cublas$lt$groupedMatmul", backend_config=$ROWS
  ROOT result = ((f32[64,32], s8[16]), f32[64,16]) tuple(gemm, second)
}
)");
  EXPECT_EQ(CountOf("pair"), nullptr);
  EXPECT_EQ(CountMarkers(), 0);
}

TEST_F(ValidPrefixExtentRewriterTest, FusionInAWhileBodyIsBounded) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

body {
  state = (f32[64,16], f32[4,16,16], s32[4]) parameter(0)
  x = f32[64,16] get-tuple-element(state), index=0
  w = f32[4,16,16] get-tuple-element(state), index=1
  group_sizes = s32[4] get-tuple-element(state), index=2
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  gemm = (f32[64,16], s8[16]) custom-call(act, w, group_sizes),
    custom_call_target="__cublas$lt$groupedMatmul", backend_config=$ROWS
  next = f32[64,16] get-tuple-element(gemm), index=0
  ROOT result = (f32[64,16], f32[4,16,16], s32[4]) tuple(next, w, group_sizes)
}

condition {
  state = (f32[64,16], f32[4,16,16], s32[4]) parameter(0)
  ROOT continue = pred[] constant(false)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  w = f32[4,16,16] parameter(1)
  sizes = s32[4] parameter(2)
  init = (f32[64,16], f32[4,16,16], s32[4]) tuple(x, w, sizes)
  ROOT loop = (f32[64,16], f32[4,16,16], s32[4]) while(init),
    condition=condition, body=body
}
)");
  EXPECT_TRUE(IsCreatedSumOf(CountOf("act"), "group_sizes"));
}

// ---------------------------------------------------------------------------
// The `select` at the root of the producer.
// ---------------------------------------------------------------------------

// The fused computation of a fusion that masks its own result: rows at or
// past n are `init`, by the meaning of `select`.
constexpr absl::string_view kMaskedSilu = R"(
fused_masked_silu {
  x = f32[64,16] parameter(0)
  n = s32[] parameter(1)
  init = f32[] parameter(2)
  gate = f32[64,16] logistic(x)
  silu = f32[64,16] multiply(x, gate)
  rows = s32[64,16] iota(), iota_dimension=0
  broadcast_n = s32[64,16] broadcast(n), dimensions={}
  is_live = pred[64,16] compare(rows, broadcast_n), direction=LT
  fill = f32[64,16] broadcast(init), dimensions={}
  ROOT masked = f32[64,16] select(is_live, silu, fill)
}
)";

// A reader that sums over the rows sees the fill, so the fusion must keep
// writing it.
TEST_F(ValidPrefixExtentRewriterTest, MaskedFusionReadByAReduceKeepsItsFill) {
  Rewrite(absl::StrCat(kMaskedSilu, R"(
fused_reduce {
  x = f32[64,16] parameter(0)
  zero = f32[] constant(0)
  ROOT sum = f32[16] reduce(x, zero), dimensions={0}, to_apply=add_f32
}

ENTRY main {
  x = f32[64,16] parameter(0)
  n = s32[] parameter(1)
  init = f32[] parameter(2)
  masked = f32[64,16] fusion(x, n, init), kind=kLoop,
    calls=fused_masked_silu
  ROOT sum = f32[16] fusion(masked), kind=kInput, calls=fused_reduce
}
)"));
  EXPECT_FALSE(changed_);
  EXPECT_EQ(CountOf("masked"), nullptr);
  EXPECT_EQ(CountMarkers(), 0);
}

// A reader that reads below the same n never sees the fill, so the fusion
// stops writing it.
TEST_F(ValidPrefixExtentRewriterTest,
       MaskedFusionReadBelowTheSameCountDropsItsFill) {
  Rewrite(absl::StrCat(kMaskedSilu, R"(
fused_mask {
  x = f32[64,16] parameter(0)
  n = s32[] parameter(1)
  rows = s32[64,16] iota(), iota_dimension=0
  broadcast_n = s32[64,16] broadcast(n), dimensions={}
  is_live = pred[64,16] compare(rows, broadcast_n), direction=LT
  zero = f32[] constant(0)
  zeros = f32[64,16] broadcast(zero), dimensions={}
  ROOT masked = f32[64,16] select(is_live, x, zeros)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  n = s32[] parameter(1)
  init = f32[] parameter(2)
  masked = f32[64,16] fusion(x, n, init), kind=kLoop,
    calls=fused_masked_silu
  ROOT remasked = f32[64,16] fusion(masked, n), kind=kLoop, calls=fused_mask
}
)"));
  EXPECT_EQ(CountOf("masked"), Find("n"));
  const HloInstruction* root = Find("masked")->fused_expression_root();
  ASSERT_TRUE(root->IsCustomCall(kValidPrefixCallTarget));
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kSelect);
}

// ---------------------------------------------------------------------------
// Readers for which no count can be inferred: the fusion keeps computing all
// rows.
// ---------------------------------------------------------------------------

TEST_F(ValidPrefixExtentRewriterTest, ReadersWithDifferentCountsDoNotBound) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

fused_sum {
  sizes = s32[4] parameter(0)
  zero = s32[] constant(0)
  ROOT sum = s32[] reduce(sizes, zero), dimensions={0}, to_apply=add_s32
}

fused_mask {
  x = f32[64,16] parameter(0)
  n = s32[] parameter(1)
  rows = s32[64,16] iota(), iota_dimension=0
  broadcast_n = s32[64,16] broadcast(n), dimensions={}
  is_live = pred[64,16] compare(rows, broadcast_n), direction=LT
  zero = f32[] constant(0)
  zeros = f32[64,16] broadcast(zero), dimensions={}
  ROOT masked = f32[64,16] select(is_live, x, zeros)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  w = f32[4,16,32] parameter(1)
  received_sizes = s32[4] parameter(2)
  group_sizes = s32[4] parameter(3)
  n = s32[] fusion(received_sizes), kind=kInput, calls=fused_sum
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  masked = f32[64,16] fusion(act, n), kind=kLoop, calls=fused_mask
  gemm = (f32[64,32], s8[16]) custom-call(act, w, group_sizes),
    custom_call_target="__cublas$lt$groupedMatmul", backend_config=$ROWS
  ROOT result = (f32[64,16], (f32[64,32], s8[16])) tuple(masked, gemm)
}
)");
  EXPECT_FALSE(changed_);
  EXPECT_EQ(CountOf("act"), nullptr);
}

// The reader is bounded by the GEMM, but its row i is row 63 - i of its
// operand, so the operand is read in the rows at or past the count.
TEST_F(ValidPrefixExtentRewriterTest, ReaderThatReversesRowsDoesNotBound) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

fused_reverse {
  x = f32[64,16] parameter(0)
  ROOT reversed = f32[64,16] reverse(x), dimensions={0}
}

ENTRY main {
  x = f32[64,16] parameter(0)
  w = f32[4,16,32] parameter(1)
  sizes = s32[4] parameter(2)
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  reversed = f32[64,16] fusion(act), kind=kLoop, calls=fused_reverse
  ROOT gemm = (f32[64,32], s8[16]) custom-call(reversed, w, sizes),
    custom_call_target="__cublas$lt$groupedMatmul", backend_config=$ROWS
}
)");
  EXPECT_NE(CountOf("reversed"), nullptr);
  EXPECT_EQ(CountOf("act"), nullptr);
}

// The mask was built elsewhere and reaches the reader as a buffer of
// booleans; nothing says which count it was built from.
TEST_F(ValidPrefixExtentRewriterTest, StoredMaskDoesNotBound) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

fused_select {
  x = f32[64,16] parameter(0)
  mask = pred[64,16] parameter(1)
  zero = f32[] constant(0)
  zeros = f32[64,16] broadcast(zero), dimensions={}
  ROOT masked = f32[64,16] select(mask, x, zeros)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  mask = pred[64,16] parameter(1)
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  ROOT masked = f32[64,16] fusion(act, mask), kind=kLoop, calls=fused_select
}
)");
  EXPECT_FALSE(changed_);
  EXPECT_EQ(CountOf("act"), nullptr);
}

// NaN * 0 is NaN: a product with the mask reads every row.
TEST_F(ValidPrefixExtentRewriterTest, MultiplicationByTheMaskDoesNotBound) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

fused_multiply {
  x = f32[64,16] parameter(0)
  n = s32[] parameter(1)
  rows = s32[64,16] iota(), iota_dimension=0
  broadcast_n = s32[64,16] broadcast(n), dimensions={}
  is_live = pred[64,16] compare(rows, broadcast_n), direction=LT
  mask = f32[64,16] convert(is_live)
  ROOT masked = f32[64,16] multiply(x, mask)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  n = s32[] parameter(1)
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  ROOT masked = f32[64,16] fusion(act, n), kind=kLoop, calls=fused_multiply
}
)");
  EXPECT_FALSE(changed_);
  EXPECT_EQ(CountOf("act"), nullptr);
}

TEST_F(ValidPrefixExtentRewriterTest, MaskThatIncludesRowNDoesNotBound) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

fused_mask {
  x = f32[64,16] parameter(0)
  n = s32[] parameter(1)
  rows = s32[64,16] iota(), iota_dimension=0
  broadcast_n = s32[64,16] broadcast(n), dimensions={}
  is_live = pred[64,16] compare(rows, broadcast_n), direction=LE
  zero = f32[] constant(0)
  zeros = f32[64,16] broadcast(zero), dimensions={}
  ROOT masked = f32[64,16] select(is_live, x, zeros)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  n = s32[] parameter(1)
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  ROOT masked = f32[64,16] fusion(act, n), kind=kLoop, calls=fused_mask
}
)");
  EXPECT_FALSE(changed_);
  EXPECT_EQ(CountOf("act"), nullptr);
}

// select(row >= n, fill, x) is the same mask, written in a form that the
// pass does not recognize.
TEST_F(ValidPrefixExtentRewriterTest, NegatedMaskDoesNotBound) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

fused_mask {
  x = f32[64,16] parameter(0)
  n = s32[] parameter(1)
  rows = s32[64,16] iota(), iota_dimension=0
  broadcast_n = s32[64,16] broadcast(n), dimensions={}
  is_padding = pred[64,16] compare(rows, broadcast_n), direction=GE
  zero = f32[] constant(0)
  zeros = f32[64,16] broadcast(zero), dimensions={}
  ROOT masked = f32[64,16] select(is_padding, zeros, x)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  n = s32[] parameter(1)
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  ROOT masked = f32[64,16] fusion(act, n), kind=kLoop, calls=fused_mask
}
)");
  EXPECT_FALSE(changed_);
  EXPECT_EQ(CountOf("act"), nullptr);
}

// A mask over segment ids keeps rows anywhere in the buffer.
TEST_F(ValidPrefixExtentRewriterTest, MaskOverSegmentIdsDoesNotBound) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

fused_mask {
  x = f32[64,16] parameter(0)
  n = s32[] parameter(1)
  segments = s32[64] parameter(2)
  broadcast_n = s32[64] broadcast(n), dimensions={}
  is_live = pred[64] compare(segments, broadcast_n), direction=LT
  mask = pred[64,16] broadcast(is_live), dimensions={0}
  zero = f32[] constant(0)
  zeros = f32[64,16] broadcast(zero), dimensions={}
  ROOT masked = f32[64,16] select(mask, x, zeros)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  n = s32[] parameter(1)
  segments = s32[64] parameter(2)
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  ROOT masked = f32[64,16] fusion(act, n, segments), kind=kLoop,
    calls=fused_mask
}
)");
  EXPECT_FALSE(changed_);
  EXPECT_EQ(CountOf("act"), nullptr);
}

// A mask over the column index keeps columns, not rows.
TEST_F(ValidPrefixExtentRewriterTest, MaskOverAnotherDimensionDoesNotBound) {
  Rewrite(R"(
fused_exp {
  x = f32[64,64] parameter(0)
  ROOT exp = f32[64,64] exponential(x)
}

fused_mask {
  x = f32[64,64] parameter(0)
  n = s32[] parameter(1)
  columns = s32[64,64] iota(), iota_dimension=1
  broadcast_n = s32[64,64] broadcast(n), dimensions={}
  is_live = pred[64,64] compare(columns, broadcast_n), direction=LT
  zero = f32[] constant(0)
  zeros = f32[64,64] broadcast(zero), dimensions={}
  ROOT masked = f32[64,64] select(is_live, x, zeros)
}

ENTRY main {
  x = f32[64,64] parameter(0)
  n = s32[] parameter(1)
  act = f32[64,64] fusion(x), kind=kLoop, calls=fused_exp
  ROOT masked = f32[64,64] fusion(act, n), kind=kLoop, calls=fused_mask
}
)");
  EXPECT_FALSE(changed_);
  EXPECT_EQ(CountOf("act"), nullptr);
}

TEST_F(ValidPrefixExtentRewriterTest, CountThatIsNotS32DoesNotBound) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

fused_mask {
  x = f32[64,16] parameter(0)
  n = s64[] parameter(1)
  rows = s64[64,16] iota(), iota_dimension=0
  broadcast_n = s64[64,16] broadcast(n), dimensions={}
  is_live = pred[64,16] compare(rows, broadcast_n), direction=LT
  zero = f32[] constant(0)
  zeros = f32[64,16] broadcast(zero), dimensions={}
  ROOT masked = f32[64,16] select(is_live, x, zeros)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  n = s64[] parameter(1)
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  ROOT masked = f32[64,16] fusion(act, n), kind=kLoop, calls=fused_mask
}
)");
  EXPECT_FALSE(changed_);
  EXPECT_EQ(CountOf("act"), nullptr);
}

// The count is computed inside the reader, from a value the producer cannot
// take as an operand.
TEST_F(ValidPrefixExtentRewriterTest, CountComputedInTheReaderDoesNotBound) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

fused_mask {
  x = f32[64,16] parameter(0)
  m = s32[] parameter(1)
  one = s32[] constant(1)
  n = s32[] add(m, one)
  rows = s32[64,16] iota(), iota_dimension=0
  broadcast_n = s32[64,16] broadcast(n), dimensions={}
  is_live = pred[64,16] compare(rows, broadcast_n), direction=LT
  zero = f32[] constant(0)
  zeros = f32[64,16] broadcast(zero), dimensions={}
  ROOT masked = f32[64,16] select(is_live, x, zeros)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  m = s32[] parameter(1)
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  ROOT masked = f32[64,16] fusion(act, m), kind=kLoop, calls=fused_mask
}
)");
  EXPECT_FALSE(changed_);
  EXPECT_EQ(CountOf("act"), nullptr);
}

TEST_F(ValidPrefixExtentRewriterTest, RaggedDimensionOtherThan0DoesNotBound) {
  Rewrite(R"(
fused_exp {
  x = f32[16,64] parameter(0)
  ROOT exp = f32[16,64] exponential(x)
}

ENTRY main {
  x = f32[16,64] parameter(0)
  w = f32[4,16,32] parameter(1)
  sizes = s32[4] parameter(2)
  act = f32[16,64] fusion(x), kind=kLoop, calls=fused_exp
  ROOT gemm = (f32[64,32], s8[16]) custom-call(act, w, sizes),
    custom_call_target="__cublas$lt$groupedMatmul",
    backend_config=$RAGGED_DIMENSION_1
}
)");
  EXPECT_FALSE(changed_);
  EXPECT_EQ(CountOf("act"), nullptr);
}

// The weights of a grouped GEMM are read in full, and so is anything passed
// to a GEMM that does not say which dimension is ragged.
TEST_F(ValidPrefixExtentRewriterTest, OtherGroupedGemmOperandsDoNotBound) {
  Rewrite(R"(
fused_exp {
  w = f32[4,16,32] parameter(0)
  ROOT exp = f32[4,16,32] exponential(w)
}

fused_neg {
  x = f32[64,16] parameter(0)
  ROOT neg = f32[64,16] negate(x)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  w = f32[4,16,32] parameter(1)
  sizes = s32[4] parameter(2)
  weights = f32[4,16,32] fusion(w), kind=kLoop, calls=fused_exp
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_neg
  gemm0 = (f32[64,32], s8[16]) custom-call(x, weights, sizes),
    custom_call_target="__cublas$lt$groupedMatmul", backend_config=$ROWS
  gemm1 = (f32[64,32], s8[16]) custom-call(act, w, sizes),
    custom_call_target="__cublas$lt$groupedMatmul"
  ROOT result = ((f32[64,32], s8[16]), (f32[64,32], s8[16]))
    tuple(gemm0, gemm1)
}
)");
  EXPECT_FALSE(changed_);
  EXPECT_EQ(CountOf("weights"), nullptr);
  EXPECT_EQ(CountOf("act"), nullptr);
}

TEST_F(ValidPrefixExtentRewriterTest, ReduceOverRowsDoesNotBound) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

fused_reduce {
  x = f32[64,16] parameter(0)
  zero = f32[] constant(0)
  ROOT sum = f32[16] reduce(x, zero), dimensions={0}, to_apply=add_f32
}

ENTRY main {
  x = f32[64,16] parameter(0)
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  ROOT sum = f32[16] fusion(act), kind=kInput, calls=fused_reduce
}
)");
  EXPECT_FALSE(changed_);
  EXPECT_EQ(CountOf("act"), nullptr);
}

TEST_F(ValidPrefixExtentRewriterTest, UnknownCustomCallDoesNotBound) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  sizes = s32[4] parameter(1)
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  ROOT call = f32[64,16] custom-call(act, sizes),
    custom_call_target="some_library_call",
    api_version=API_VERSION_TYPED_FFI
}
)");
  EXPECT_FALSE(changed_);
  EXPECT_EQ(CountOf("act"), nullptr);
}

TEST_F(ValidPrefixExtentRewriterTest, ResultOfTheComputationIsNotBounded) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  ROOT act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
}
)");
  EXPECT_FALSE(changed_);
  EXPECT_EQ(CountOf("act"), nullptr);
}

// One reader reads a prefix and the other returns the value to the caller.
TEST_F(ValidPrefixExtentRewriterTest, OneReaderOfAllRowsIsEnoughNotToBound) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  w = f32[4,16,32] parameter(1)
  sizes = s32[4] parameter(2)
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  gemm = (f32[64,32], s8[16]) custom-call(act, w, sizes),
    custom_call_target="__cublas$lt$groupedMatmul", backend_config=$ROWS
  ROOT result = (f32[64,16], (f32[64,32], s8[16])) tuple(act, gemm)
}
)");
  EXPECT_FALSE(changed_);
  EXPECT_EQ(CountOf("act"), nullptr);
}

// ---------------------------------------------------------------------------
// Fusions that the generic loop emitter does not compile.
// ---------------------------------------------------------------------------

TEST_F(ValidPrefixExtentRewriterTest, FusionEmittedAsACopyIsNotBounded) {
  Rewrite(R"(
fused_copy {
  x = f32[64,16] parameter(0)
  ROOT copy = f32[64,16] copy(x)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  w = f32[4,16,32] parameter(1)
  sizes = s32[4] parameter(2)
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_copy
  ROOT gemm = (f32[64,32], s8[16]) custom-call(act, w, sizes),
    custom_call_target="__cublas$lt$groupedMatmul", backend_config=$ROWS
}
)");
  EXPECT_FALSE(changed_);
  EXPECT_EQ(CountOf("act"), nullptr);
}

TEST_F(ValidPrefixExtentRewriterTest, DynamicUpdateSliceFusionIsNotBounded) {
  Rewrite(R"(
fused_update {
  x = f32[64,16] parameter(0)
  update = f32[8,16] parameter(1)
  start = s32[] parameter(2)
  zero = s32[] constant(0)
  ROOT updated = f32[64,16] dynamic-update-slice(x, update, start, zero)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  update = f32[8,16] parameter(1)
  start = s32[] parameter(2)
  w = f32[4,16,32] parameter(3)
  sizes = s32[4] parameter(4)
  act = f32[64,16] fusion(x, update, start), kind=kLoop, calls=fused_update
  ROOT gemm = (f32[64,32], s8[16]) custom-call(act, w, sizes),
    custom_call_target="__cublas$lt$groupedMatmul", backend_config=$ROWS
}
)");
  EXPECT_FALSE(changed_);
  EXPECT_EQ(CountOf("act"), nullptr);
}

TEST_F(ValidPrefixExtentRewriterTest, ReductionFusionIsNotBounded) {
  Rewrite(R"(
fused_reduce {
  x = f32[64,16,8] parameter(0)
  zero = f32[] constant(0)
  ROOT sum = f32[64,16] reduce(x, zero), dimensions={2}, to_apply=add_f32
}

ENTRY main {
  x = f32[64,16,8] parameter(0)
  w = f32[4,16,32] parameter(1)
  sizes = s32[4] parameter(2)
  act = f32[64,16] fusion(x), kind=kInput, calls=fused_reduce
  ROOT gemm = (f32[64,32], s8[16]) custom-call(act, w, sizes),
    custom_call_target="__cublas$lt$groupedMatmul", backend_config=$ROWS
}
)");
  EXPECT_FALSE(changed_);
  EXPECT_EQ(CountOf("act"), nullptr);
}

TEST_F(ValidPrefixExtentRewriterTest, RowsNotInMemoryOrderAreNotBounded) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16]{0,1} parameter(0)
  ROOT exp = f32[64,16]{0,1} exponential(x)
}

ENTRY main {
  x = f32[64,16]{0,1} parameter(0)
  w = f32[4,16,32] parameter(1)
  sizes = s32[4] parameter(2)
  act = f32[64,16]{0,1} fusion(x), kind=kLoop, calls=fused_exp
  ROOT gemm = (f32[64,32], s8[16]) custom-call(act, w, sizes),
    custom_call_target="__cublas$lt$groupedMatmul", backend_config=$ROWS
}
)");
  EXPECT_FALSE(changed_);
  EXPECT_EQ(CountOf("act"), nullptr);
}

// ---------------------------------------------------------------------------
// The count.
// ---------------------------------------------------------------------------

// The only existing sum of the group sizes is a fusion that also takes the
// candidate as an operand (and ignores it). Using it as the count would
// create a cycle, so the pass creates a sum of its own.
TEST_F(ValidPrefixExtentRewriterTest, CountThatDependsOnTheFusionIsNotUsed) {
  // The only existing sum of the group sizes is scheduled after the fusion
  // through a control dependency, so it cannot become an operand of the fusion.
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

fused_sum {
  sizes = s32[4] parameter(0)
  zero = s32[] constant(0)
  ROOT sum = s32[] reduce(sizes, zero), dimensions={0}, to_apply=add_s32
}

ENTRY main {
  x = f32[64,16] parameter(0)
  w = f32[4,16,32] parameter(1)
  sizes = s32[4] parameter(2)
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  late_sum = s32[] fusion(sizes), kind=kInput, calls=fused_sum,
    control-predecessors={act}
  gemm = (f32[64,32], s8[16]) custom-call(act, w, sizes),
    custom_call_target="__cublas$lt$groupedMatmul", backend_config=$ROWS
  ROOT result = (s32[], (f32[64,32], s8[16])) tuple(late_sum, gemm)
}
)");
  ASSERT_NE(CountOf("act"), nullptr);
  EXPECT_NE(CountOf("act"), Find("late_sum"));
  EXPECT_TRUE(IsCreatedSumOf(CountOf("act"), "sizes"));
}

TEST_F(ValidPrefixExtentRewriterTest, MarkerPresentBeforeThePassIsRemoved) {
  Rewrite(R"(
fused_neg {
  x = f32[64,16] parameter(0)
  ROOT neg = f32[64,16] negate(x)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  n = s32[] parameter(1)
  bounded = f32[64,16] custom-call(x, n), custom_call_target="xla.valid_prefix"
  ROOT neg = f32[64,16] fusion(bounded), kind=kLoop, calls=fused_neg
}
)");
  EXPECT_TRUE(changed_);
  EXPECT_EQ(CountMarkers(), 0);
  EXPECT_EQ(Find("neg")->operand(0), Find("x"));
}

TEST_F(ValidPrefixExtentRewriterTest, MarkerInAFusionBeforeThePassIsRemoved) {
  // Nothing reads the result below a count, so the marker must go, together
  // with the count operand that only it used.
  Rewrite(R"(
fused_neg {
  x = f32[64,16] parameter(0)
  n = s32[] parameter(1)
  neg = f32[64,16] negate(x)
  ROOT bounded = f32[64,16] custom-call(neg, n),
    custom_call_target="xla.valid_prefix"
}

ENTRY main {
  x = f32[64,16] parameter(0)
  n = s32[] parameter(1)
  ROOT neg = f32[64,16] fusion(x, n), kind=kLoop, calls=fused_neg
}
)");
  EXPECT_TRUE(changed_);
  EXPECT_EQ(CountMarkers(), 0);
  EXPECT_EQ(Find("neg")->operand_count(), 1);
  EXPECT_EQ(Find("neg")->fused_expression_root()->opcode(), HloOpcode::kNegate);
}

TEST_F(ValidPrefixExtentRewriterTest, RunningThePassAgainChangesNothing) {
  Rewrite(R"(
fused_bias {
  x = f32[64,16] parameter(0)
  bias = f32[16] parameter(1)
  broadcast_bias = f32[64,16] broadcast(bias), dimensions={1}
  ROOT biased = f32[64,16] add(x, broadcast_bias)
}

fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  bias = f32[16] parameter(1)
  w = f32[4,16,32] parameter(2)
  sizes = s32[4] parameter(3)
  biased = f32[64,16] fusion(x, bias), kind=kLoop, calls=fused_bias
  act = f32[64,16] fusion(biased), kind=kLoop, calls=fused_exp
  ROOT gemm = (f32[64,32], s8[16]) custom-call(act, w, sizes),
    custom_call_target="__cublas$lt$groupedMatmul", backend_config=$ROWS
}
)");
  ASSERT_EQ(CountMarkers(), 2);
  const int64_t instruction_count =
      module_->entry_computation()->instruction_count();
  ValidPrefixExtentRewriter rewriter(device_info_);
  ASSERT_OK(RunHloPass(&rewriter, module_.get()).status());
  module_->VerifyOrAddFailure("after the second run");
  // The markers and the sum are removed and placed again.
  EXPECT_EQ(module_->entry_computation()->instruction_count(),
            instruction_count);
  EXPECT_EQ(CountMarkers(), 2);
  EXPECT_TRUE(IsCreatedSumOf(CountOf("act"), "sizes"));
  EXPECT_EQ(CountOf("biased"), CountOf("act"));
  EXPECT_EQ(Find("act")->operand_count(), 2);
  EXPECT_EQ(Find("biased")->operand_count(), 3);
}

// ---------------------------------------------------------------------------
// Custom calls that declare how they read their operands.
// ---------------------------------------------------------------------------

TEST_F(ValidPrefixExtentRewriterTest, DeclaredCustomCallBoundsItsProducer) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  w = f32[4,16,32] parameter(1)
  sizes = s32[4] parameter(2)
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  ROOT call = f32[64,32] custom-call(act, w, sizes),
    custom_call_target="library_grouped_gemm",
    api_version=API_VERSION_TYPED_FFI,
    frontend_attributes={valid_prefix_reads="0:2"}
}
)");
  EXPECT_TRUE(IsCreatedSumOf(CountOf("act"), "sizes"));
}

TEST_F(ValidPrefixExtentRewriterTest, DeclaredCustomCallWithAScalarCount) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  n = s32[] parameter(1)
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  ROOT call = f32[64,16] custom-call(act, n),
    custom_call_target="library_call",
    api_version=API_VERSION_TYPED_FFI,
    frontend_attributes={valid_prefix_reads="0:1"}
}
)");
  EXPECT_EQ(CountOf("act"), Find("n"));
}

// DynamicSliceFusionRewriter wraps a custom call in a kCustom fusion when its
// operands are slices; the declaration is read through the fusion.
TEST_F(ValidPrefixExtentRewriterTest,
       DeclaredCustomCallInADynamicSliceFusionBoundsItsProducer) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

fused_call {
  act = f32[64,16] parameter(0)
  weights = f32[3,4,16,32] parameter(1)
  sizes = s32[4] parameter(2)
  layer = s32[] parameter(3)
  zero = s32[] constant(0)
  slice = f32[1,4,16,32] dynamic-slice(weights, layer, zero, zero, zero),
    dynamic_slice_sizes={1,4,16,32}
  w = f32[4,16,32] bitcast(slice)
  ROOT call = f32[64,32] custom-call(act, w, sizes),
    custom_call_target="library_grouped_gemm",
    api_version=API_VERSION_TYPED_FFI,
    frontend_attributes={valid_prefix_reads="0:2"}
}

ENTRY main {
  x = f32[64,16] parameter(0)
  weights = f32[3,4,16,32] parameter(1)
  sizes = s32[4] parameter(2)
  layer = s32[] parameter(3)
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  ROOT call = f32[64,32] fusion(act, weights, sizes, layer), kind=kCustom,
    calls=fused_call
}
)");
  EXPECT_TRUE(IsCreatedSumOf(CountOf("act"), "sizes"));
}

TEST_F(ValidPrefixExtentRewriterTest, UndeclaredOperandDoesNotBound) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  y = f32[64,16] parameter(1)
  sizes = s32[4] parameter(2)
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  ROOT call = f32[64,32] custom-call(y, act, sizes),
    custom_call_target="library_grouped_gemm",
    api_version=API_VERSION_TYPED_FFI,
    frontend_attributes={valid_prefix_reads="0:2"}
}
)");
  EXPECT_FALSE(changed_);
  EXPECT_EQ(CountOf("act"), nullptr);
}

TEST_F(ValidPrefixExtentRewriterTest, MalformedDeclarationDoesNotBound) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  sizes = s32[4] parameter(1)
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  ROOT call = f32[64,32] custom-call(act, sizes),
    custom_call_target="library_grouped_gemm",
    api_version=API_VERSION_TYPED_FFI,
    frontend_attributes={valid_prefix_reads="0:1:2,x"}
}
)");
  EXPECT_FALSE(changed_);
  EXPECT_EQ(CountOf("act"), nullptr);
}

// A count that is not an s32 scalar or vector cannot be compared with the
// counts of other readers.
TEST_F(ValidPrefixExtentRewriterTest, DeclaredCountOfAnotherTypeDoesNotBound) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  sizes = s64[4] parameter(1)
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  ROOT call = f32[64,32] custom-call(act, sizes),
    custom_call_target="library_grouped_gemm",
    api_version=API_VERSION_TYPED_FFI,
    frontend_attributes={valid_prefix_reads="0:1"}
}
)");
  EXPECT_FALSE(changed_);
  EXPECT_EQ(CountOf("act"), nullptr);
}

// The handler writes its result into the operand's buffer.
TEST_F(ValidPrefixExtentRewriterTest, OperandAliasedToTheResultDoesNotBound) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  sizes = s32[4] parameter(1)
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  ROOT call = f32[64,16] custom-call(act, sizes),
    custom_call_target="library_call",
    api_version=API_VERSION_TYPED_FFI,
    output_to_operand_aliasing={{}: (0, {})},
    frontend_attributes={valid_prefix_reads="0:1"}
}
)");
  EXPECT_FALSE(changed_);
  EXPECT_EQ(CountOf("act"), nullptr);
}

// ---------------------------------------------------------------------------
// Custom calls that can skip filling the rows at or past their count.
// ---------------------------------------------------------------------------

// A call that writes its result below sum(sizes) and fills the rest, followed
// by `reader`.
std::string FillingCallReadBy(absl::string_view reader) {
  return absl::StrCat(R"(
fused_mask {
  x = f32[64,16] parameter(0)
  n = s32[] parameter(1)
  rows = s32[64,16] iota(), iota_dimension=0
  broadcast_n = s32[64,16] broadcast(n), dimensions={}
  is_live = pred[64,16] compare(rows, broadcast_n), direction=LT
  zero = f32[] constant(0)
  zeros = f32[64,16] broadcast(zero), dimensions={}
  ROOT masked = f32[64,16] select(is_live, x, zeros)
}

fused_neg {
  x = f32[64,16] parameter(0)
  ROOT neg = f32[64,16] negate(x)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  w = f32[4,16,16] parameter(1)
  sizes = s32[4] parameter(2)
  other_sizes = s32[4] parameter(3)
  n = s32[] parameter(4)
  call = f32[64,16] custom-call(x, w, sizes),
    custom_call_target="library_grouped_gemm",
    api_version=API_VERSION_TYPED_FFI,
    frontend_attributes={valid_prefix_fill="0:2:skip_tail_fill"},
    backend_config="{groups = 4 : i64, skip_tail_fill = false}"
)",
                      reader, "}\n");
}

// The call's attribute dictionary, as the handler will be called with it.
bool HasAttribute(const HloInstruction* call, absl::string_view attribute) {
  return absl::StrContains(call->raw_backend_config_string(), attribute);
}

TEST_F(ValidPrefixExtentRewriterTest, FillIsSkippedWhenNobodyReadsIt) {
  Rewrite(FillingCallReadBy(R"(
  ROOT gemm = (f32[64,16], s8[16]) custom-call(call, w, sizes),
    custom_call_target="__cublas$lt$groupedMatmul", backend_config=$ROWS
)"));
  EXPECT_TRUE(changed_);
  EXPECT_TRUE(HasAttribute(Find("call"), "skip_tail_fill = true"));
  EXPECT_TRUE(HasAttribute(Find("call"), "groups = 4"));
}

TEST_F(ValidPrefixExtentRewriterTest,
       FillIsSkippedWhenABoundedFusionReadsTheResult) {
  Rewrite(FillingCallReadBy(R"(
  neg = f32[64,16] fusion(call), kind=kLoop, calls=fused_neg
  ROOT gemm = (f32[64,16], s8[16]) custom-call(neg, w, sizes),
    custom_call_target="__cublas$lt$groupedMatmul", backend_config=$ROWS
)"));
  EXPECT_NE(CountOf("neg"), nullptr);
  EXPECT_TRUE(HasAttribute(Find("call"), "skip_tail_fill = true"));
  EXPECT_TRUE(HasAttribute(Find("call"), "groups = 4"));
}

TEST_F(ValidPrefixExtentRewriterTest, FillIsKeptWhenAReaderReadsAllRows) {
  Rewrite(FillingCallReadBy(R"(
  ROOT neg = f32[64,16] fusion(call), kind=kLoop, calls=fused_neg
)"));
  EXPECT_FALSE(changed_);
  EXPECT_TRUE(HasAttribute(Find("call"), "skip_tail_fill = false"));
}

TEST_F(ValidPrefixExtentRewriterTest, FillIsKeptWhenTheReaderUsesAnotherCount) {
  Rewrite(FillingCallReadBy(R"(
  masked = f32[64,16] fusion(call, n), kind=kLoop, calls=fused_mask
  gemm = (f32[64,16], s8[16]) custom-call(call, w, other_sizes),
    custom_call_target="__cublas$lt$groupedMatmul", backend_config=$ROWS
  ROOT result = (f32[64,16], (f32[64,16], s8[16])) tuple(masked, gemm)
)"));
  EXPECT_FALSE(changed_);
  EXPECT_TRUE(HasAttribute(Find("call"), "skip_tail_fill = false"));
}

// The handler adds up every entry of a vector that it takes as a count. If
// the producer of that vector were bounded, the sum that bounds the data
// would include rows that are no longer written.
TEST_F(ValidPrefixExtentRewriterTest, OperandUsedAsACountIsReadInAllRows) {
  Rewrite(R"(
fused_exp {
  x = f32[64,16] parameter(0)
  ROOT exp = f32[64,16] exponential(x)
}

fused_clip {
  raw = s32[8] parameter(0)
  zero = s32[] constant(0)
  zeros = s32[8] broadcast(zero), dimensions={}
  ROOT clipped = s32[8] maximum(raw, zeros)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  raw = s32[8] parameter(1)
  groups = s32[] parameter(2)
  act = f32[64,16] fusion(x), kind=kLoop, calls=fused_exp
  sizes = s32[8] fusion(raw), kind=kLoop, calls=fused_clip
  ROOT call = f32[64,16] custom-call(act, sizes, groups),
    custom_call_target="library_call",
    api_version=API_VERSION_TYPED_FFI,
    frontend_attributes={valid_prefix_reads="0:1,1:2"}
}
)");
  EXPECT_EQ(CountOf("sizes"), nullptr);
  EXPECT_TRUE(IsCreatedSumOf(CountOf("act"), "sizes"));
}

// One attribute switches the fill of the whole call, so a declaration for
// two results is not acted on: the second result is read in all rows here.
TEST_F(ValidPrefixExtentRewriterTest, FillDeclarationForTwoResultsIsIgnored) {
  Rewrite(R"(
fused_mask {
  a = f32[64,16] parameter(0)
  n = s32[] parameter(1)
  rows = s32[64,16] iota(), iota_dimension=0
  bound = s32[64,16] broadcast(n), dimensions={}
  is_live = pred[64,16] compare(rows, bound), direction=LT
  zero = f32[] constant(0)
  zeros = f32[64,16] broadcast(zero), dimensions={}
  ROOT masked = f32[64,16] select(is_live, a, zeros)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  n = s32[] parameter(1)
  call = (f32[64,16], f32[64,16]) custom-call(x, n),
    custom_call_target="library_call",
    api_version=API_VERSION_TYPED_FFI,
    frontend_attributes={valid_prefix_fill="0:1:skip_tail_fill,1:1:skip_tail_fill"},
    backend_config="{skip_tail_fill = false}"
  first = f32[64,16] get-tuple-element(call), index=0
  second = f32[64,16] get-tuple-element(call), index=1
  masked = f32[64,16] fusion(first, n), kind=kLoop, calls=fused_mask
  ROOT result = (f32[64,16], f32[64,16]) tuple(masked, second)
}
)");
  EXPECT_FALSE(changed_);
  EXPECT_TRUE(HasAttribute(Find("call"), "skip_tail_fill = false"));
}

// The handler does not declare the attribute, so it must not receive it.
TEST_F(ValidPrefixExtentRewriterTest, UndeclaredFillAttributeIsNotAdded) {
  Rewrite(R"(
ENTRY main {
  x = f32[64,16] parameter(0)
  w = f32[4,16,16] parameter(1)
  sizes = s32[4] parameter(2)
  call = f32[64,16] custom-call(x, w, sizes),
    custom_call_target="library_grouped_gemm",
    api_version=API_VERSION_TYPED_FFI,
    frontend_attributes={valid_prefix_fill="0:2:skip_tail_fill"},
    backend_config="{groups = 4 : i64}"
  ROOT gemm = (f32[64,16], s8[16]) custom-call(call, w, sizes),
    custom_call_target="__cublas$lt$groupedMatmul", backend_config=$ROWS
}
)");
  EXPECT_FALSE(changed_);
  EXPECT_FALSE(HasAttribute(Find("call"), "skip_tail_fill"));
  EXPECT_TRUE(HasAttribute(Find("call"), "groups = 4"));
}

// A tuple result, as produced by a handler that also returns a workspace.
TEST_F(ValidPrefixExtentRewriterTest, FillOfATupleElementIsSkipped) {
  Rewrite(R"(
ENTRY main {
  x = f32[64,16] parameter(0)
  w = f32[4,16,16] parameter(1)
  sizes = s32[4] parameter(2)
  call = (f32[64,16], u8[64]) custom-call(x, w, sizes),
    custom_call_target="library_grouped_gemm",
    api_version=API_VERSION_TYPED_FFI,
    frontend_attributes={valid_prefix_fill="0:2:skip_tail_fill"},
    backend_config="{skip_tail_fill = false}"
  out = f32[64,16] get-tuple-element(call), index=0
  workspace = u8[64] get-tuple-element(call), index=1
  gemm = (f32[64,16], s8[16]) custom-call(out, w, sizes),
    custom_call_target="__cublas$lt$groupedMatmul", backend_config=$ROWS
  ROOT result = ((f32[64,16], s8[16]), u8[64]) tuple(gemm, workspace)
}
)");
  EXPECT_TRUE(changed_);
  EXPECT_TRUE(HasAttribute(Find("call"), "skip_tail_fill = true"));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
