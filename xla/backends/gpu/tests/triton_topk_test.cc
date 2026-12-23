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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"  // IWYU pragma: keep
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/substitute.h"
#include "xla/backends/gpu/codegen/triton/support.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/tests/hlo_pjrt_gpu_test_base.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/primitive_util.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tests/literal_test_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

struct TopKCase {
  PrimitiveType type;
  std::vector<int64_t> dims;
  int64_t k;
};

std::string CaseName(const ::testing::TestParamInfo<TopKCase>& info) {
  return absl::StrCat(
      primitive_util::LowercasePrimitiveTypeName(info.param.type), "_Dims",
      absl::StrJoin(info.param.dims, "x"), "K", info.param.k);
}

// Counts Triton fusions containing both a TopK and the requested opcode.
int64_t CountTritonTopKFusions(const HloModule& module,
                               HloOpcode opcode = HloOpcode::kTopK) {
  int64_t count = 0;
  for (const HloComputation* computation : module.computations()) {
    for (const HloInstruction* instr : computation->instructions()) {
      if (instr->opcode() != HloOpcode::kFusion) {
        continue;
      }
      auto config = instr->backend_config<GpuBackendConfig>();
      if (!config.ok() ||
          config->fusion_backend_config().kind() != "__triton") {
        continue;
      }
      auto fused = instr->fused_instructions_computation()->instructions();
      if (absl::c_any_of(fused, HloPredicateIsOp<HloOpcode::kTopK>) &&
          absl::c_any_of(fused, [&](const HloInstruction* fused_instr) {
            return fused_instr->opcode() == opcode;
          })) {
        ++count;
      }
    }
  }
  return count;
}

bool HasTritonTopKFusion(const HloModule& module) {
  return CountTritonTopKFusions(module) > 0;
}

// Integers in [-8, 8] with many ties, plus (unless `finite`) quiet NaNs of
// both signs and infinities, and signed zeros at row-dependent positions.
Literal MakeF32Input(const Shape& shape, bool finite = false) {
  Literal input = Literal::Make(shape).value();
  const int64_t n = shape.dimensions().back();
  CHECK_OK(input.PopulateLinear<float>([&](int64_t i) {
    const int64_t row = i / n;
    const int64_t col = i % n;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    if (finite) {
      if (col == (row * 47 + 2) % n) return -0.0f;
      return static_cast<float>((row * 7 + col * 13) % 17 - 8);
    }
    // Force later chunks to contribute winners, including in the recursive
    // merge. The periodic background alone fills the top K in chunk zero.
    if (n > 16384) {
      if (col == n - 1 - row % 4) return 100.0f;
      if (col == n / 3 || col == n / 2) return 90.0f;
      if (col == n - 5) return -100.0f;  // Winner after negate.
    }
    if (col == (row * 31) % n) return nan;
    if (col == (row * 37 + 5) % n) return std::copysign(nan, -1.0f);
    if (col == (row * 41 + 3) % n) return inf;
    if (col == (row * 43 + 11) % n) return -inf;
    if (col == (row * 47 + 2) % n) return -0.0f;
    return static_cast<float>((row * 7 + col * 13) % 17 - 8);
  }));
  return input;
}

class TritonTopKTestBase : public HloPjRtGpuTestBase {
 protected:
  void SetUp() override {
    HloPjRtGpuTestBase::SetUp();
    if (!device_description().gpu_compute_capability().IsRocm()) {
      GTEST_SKIP() << "Triton TopK routing is enabled only on ROCm.";
    }
    absl::Status triton_support = EnsureTritonSupportsComputeCapability(
        device_description().gpu_compute_capability());
    if (!triton_support.ok()) {
      GTEST_SKIP() << triton_support;
    }
  }

  HloModuleConfig ConfigWithTritonTopK(bool enable) {
    HloModuleConfig config = GetModuleConfigForTest();
    config.mutable_debug_options().set_xla_gpu_experimental_enable_triton_topk(
        enable);
    return config;
  }

  // Runs `hlo`, whose root is a TopK of `type` values, with the Triton TopK on
  // and off, and expects the same indices and the values at those indices. For
  // BF16, `input` must be the TopK operand.
  void ExpectSameResultWithTritonTopK(const std::string& hlo,
                                      const Literal& input,
                                      PrimitiveType type) {
    auto run = [&](bool enable) -> absl::StatusOr<Literal> {
      ABSL_ASSIGN_OR_RETURN(
          std::unique_ptr<VerifiedHloModule> module,
          ParseAndReturnVerifiedModule(hlo, ConfigWithTritonTopK(enable)));
      return Execute(std::move(module), {&input});
    };
    ASSERT_OK_AND_ASSIGN(Literal triton_tuple, run(true));
    ASSERT_OK_AND_ASSIGN(Literal default_tuple, run(false));
    std::vector<Literal> triton_result = triton_tuple.DecomposeTuple();
    std::vector<Literal> default_result = default_tuple.DecomposeTuple();
    ASSERT_EQ(triton_result.size(), 2);
    ASSERT_EQ(default_result.size(), 2);

    const Shape bits_shape = ShapeUtil::ChangeElementType(
        default_result[0].shape(), type == BF16 ? U16 : U32);
    ASSERT_OK_AND_ASSIGN(Literal triton_bits,
                         triton_result[0].BitcastConvert(bits_shape));
    ASSERT_TRUE(LiteralTestUtil::Equal(default_result[1], triton_result[1]));
    if (type == BF16) {
      // The default packed sort converts its winners through F32, which can
      // canonicalize BF16 NaNs. Check the selected input bits directly.
      ASSERT_OK_AND_ASSIGN(Literal input_bits,
                           input.BitcastConvert(ShapeUtil::ChangeElementType(
                               input.shape(), U16)));
      const auto indices = default_result[1].data<int32_t>();
      const auto source = input_bits.data<uint16_t>();
      const auto values = triton_bits.data<uint16_t>();
      const int64_t n = input.shape().dimensions().back();
      const int64_t k = bits_shape.dimensions().back();
      for (int64_t i = 0; i < ShapeUtil::ElementsIn(bits_shape); ++i) {
        ASSERT_GE(indices[i], 0);
        ASSERT_LT(indices[i], n);
        EXPECT_EQ(values[i], source[(i / k) * n + indices[i]]) << i;
      }
    } else {
      ASSERT_OK_AND_ASSIGN(Literal default_bits,
                           default_result[0].BitcastConvert(bits_shape));
      EXPECT_TRUE(LiteralTestUtil::Equal(default_bits, triton_bits));
    }
  }
};

class TritonTopKTest : public TritonTopKTestBase,
                       public ::testing::WithParamInterface<TopKCase> {};

class TritonTopKSignedZeroTest
    : public TritonTopKTestBase,
      public ::testing::WithParamInterface<PrimitiveType> {};

// MakeF32Input rows have enough positive values to exclude both zeros.
TEST_P(TritonTopKSignedZeroTest, OrdersPositiveZeroAboveNegativeZero) {
  const PrimitiveType type = GetParam();
  const std::string hlo = absl::Substitute(
      R"(
HloModule topk

ENTRY main {
  x = $0[4] parameter(0)
  ROOT topk = ($0[2], s32[2]) topk(x), k=2, largest=true
})",
      primitive_util::LowercasePrimitiveTypeName(type));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized,
                       GetOptimizedModule(hlo, ConfigWithTritonTopK(true)));
  EXPECT_TRUE(HasTritonTopKFusion(*optimized));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(hlo, ConfigWithTritonTopK(true)));
  ASSERT_OK_AND_ASSIGN(
      const Literal input,
      LiteralUtil::CreateR1<float>({-0.0f, 0.0f, -1, -2}).Convert(type));
  ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(module), {&input}));
  std::vector<Literal> outputs = result.DecomposeTuple();
  ASSERT_EQ(outputs.size(), 2);
  const Literal expected_bits =
      type == BF16 ? LiteralUtil::CreateR1<uint16_t>({0x0000, 0x8000})
                   : LiteralUtil::CreateR1<uint32_t>({0x00000000, 0x80000000});
  ASSERT_OK_AND_ASSIGN(Literal bits,
                       outputs[0].BitcastConvert(expected_bits.shape()));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected_bits, bits));
  EXPECT_TRUE(LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>({1, 0}),
                                     outputs[1]));
}

INSTANTIATE_TEST_SUITE_P(TritonTopKTestSuite, TritonTopKSignedZeroTest,
                         ::testing::Values(F32, BF16));

TEST_F(TritonTopKTestBase, EmptyBatchMatchesDefaultPath) {
  const std::string kHlo = R"hlo(
HloModule topk

ENTRY main {
  x = f32[0,8192] parameter(0)
  ROOT topk = (f32[0,16], s32[0,16]) topk(x), k=16, largest=true
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized,
                       GetOptimizedModule(kHlo, ConfigWithTritonTopK(true)));
  EXPECT_FALSE(HasTritonTopKFusion(*optimized));
  ASSERT_OK_AND_ASSIGN(const Literal input,
                       Literal::Make(ShapeUtil::MakeShape(F32, {0, 8192})));
  ExpectSameResultWithTritonTopK(kHlo, input, F32);
}

TEST_F(TritonTopKTestBase, RecoversOriginalColumnsAcrossChunks) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule topk
ENTRY main {
  x = f32[100003] parameter(0)
  ROOT topk = (f32[4], s32[4]) topk(x), k=4, largest=true
})hlo";
  ASSERT_OK_AND_ASSIGN(auto optimized,
                       GetOptimizedModule(kHlo, ConfigWithTritonTopK(true)));
  ASSERT_TRUE(HasTritonTopKFusion(*optimized));
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                        kHlo, ConfigWithTritonTopK(true)));
  // With 25 chunks of 4001, the winners include the first column of chunk 1,
  // the last real column before padding, and a tie across chunks 0 and 2.
  std::vector<float> data(100003, 0.0f);
  data[4001] = 100.0f;
  data[100002] = 95.0f;
  data[7] = data[8010] = 90.0f;
  const Literal input = LiteralUtil::CreateR1<float>(data);
  ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(module), {&input}));
  std::vector<Literal> outputs = result.DecomposeTuple();
  ASSERT_EQ(outputs.size(), 2);
  EXPECT_TRUE(LiteralTestUtil::Equal(
      LiteralUtil::CreateR1<float>({100, 95, 90, 90}), outputs[0]));
  EXPECT_TRUE(LiteralTestUtil::Equal(
      LiteralUtil::CreateR1<int32_t>({4001, 100002, 7, 8010}), outputs[1]));
}

TEST_F(TritonTopKTestBase, Bf16BitonicSplitPreservesBitsAndOriginalColumns) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule topk
ENTRY main {
  x = bf16[9999] parameter(0)
  ROOT topk = (bf16[16], s32[16]) topk(x), k=16, largest=true
})hlo";
  ASSERT_OK_AND_ASSIGN(auto optimized,
                       GetOptimizedModule(kHlo, ConfigWithTritonTopK(true)));
  // Both the chunk selection and the final merge must run through Triton.
  ASSERT_GE(CountTritonTopKFusions(*optimized), 2);
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                        kHlo, ConfigWithTritonTopK(true)));

  // Twenty chunks of 500. The real lowest-order values tie with padding,
  // so the remaining nine winners must be the first nine real columns.
  std::vector<uint16_t> bits(9999, 0xffff);
  bits[9998] = 0x7fc2;             // Positive NaN in the last real column.
  bits[499] = bits[500] = 0x3f80;  // Equal values across the first boundary.
  bits[9997] = 0x0000;  // +0 must precede -0 despite its larger index.
  bits[42] = 0x8000;
  bits[1000] = 0xff80;  // Negative infinity.
  bits[9499] = 0xffc1;  // Negative NaN with a distinct payload.
  ASSERT_OK_AND_ASSIGN(Literal input,
                       LiteralUtil::CreateR1<uint16_t>(bits).BitcastConvert(
                           ShapeUtil::MakeShape(BF16, {9999})));
  ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(module), {&input}));
  std::vector<Literal> outputs = result.DecomposeTuple();
  ASSERT_EQ(outputs.size(), 2);
  const std::vector<int32_t> expected_indices = {
      9998, 499, 500, 9997, 42, 1000, 9499, 0, 1, 2, 3, 4, 5, 6, 7, 8};
  EXPECT_TRUE(LiteralTestUtil::Equal(
      LiteralUtil::CreateR1<int32_t>(expected_indices), outputs[1]));
  std::vector<uint16_t> expected_bits;
  expected_bits.reserve(expected_indices.size());
  for (int32_t index : expected_indices) {
    expected_bits.push_back(bits[index]);
  }
  ASSERT_OK_AND_ASSIGN(
      Literal actual_bits,
      outputs[0].BitcastConvert(ShapeUtil::MakeShape(U16, {16})));
  EXPECT_TRUE(LiteralTestUtil::Equal(
      LiteralUtil::CreateR1<uint16_t>(expected_bits), actual_bits));
}

// Use the default path to identify the winning indices under total order.
TEST_P(TritonTopKTest, MatchesDefaultIndicesAndPreservesValues) {
  const TopKCase& c = GetParam();
  std::vector<int64_t> out_dims = c.dims;
  out_dims.back() = c.k;
  const std::string hlo = absl::Substitute(
      R"(
HloModule topk

ENTRY main {
  x = $3[$0] parameter(0)
  ROOT topk = ($3[$1], s32[$1]) topk(x), k=$2, largest=true
})",
      absl::StrJoin(c.dims, ","), absl::StrJoin(out_dims, ","), c.k,
      primitive_util::LowercasePrimitiveTypeName(c.type));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> triton_optimized,
                       GetOptimizedModule(hlo, ConfigWithTritonTopK(true)));
  EXPECT_TRUE(HasTritonTopKFusion(*triton_optimized));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> default_optimized,
                       GetOptimizedModule(hlo, ConfigWithTritonTopK(false)));
  EXPECT_FALSE(HasTritonTopKFusion(*default_optimized));

  ASSERT_OK_AND_ASSIGN(
      const Literal input,
      MakeF32Input(ShapeUtil::MakeShape(F32, c.dims)).Convert(c.type));
  ExpectSameResultWithTritonTopK(hlo, input, c.type);
}

INSTANTIATE_TEST_SUITE_P(
    TritonTopKTestSuite, TritonTopKTest,
    ::testing::Values(
        // The row is padded to 1024 elements.
        TopKCase{F32, {64, 1000}, 8}, TopKCase{BF16, {64, 1000}, 8},
        // k is padded to 32.
        TopKCase{F32, {64, 1000}, 20},
        // Rank 1.
        TopKCase{F32, {1000}, 4},
        // The longest row and the largest k.
        TopKCase{F32, {4, 16384}, 128}, TopKCase{BF16, {4, 16384}, 128},
        // Split rows; 100003 and 50000 need a padded last chunk.
        TopKCase{F32, {4, 100003}, 8}, TopKCase{BF16, {4, 50000}, 8},
        TopKCase{F32, {100000}, 16}, TopKCase{F32, {8, 32768}, 128},
        // Split for the bitonic selection although the row fits one tile.
        TopKCase{BF16, {4, 9999}, 16},
        // The candidates of the chunks are split again.
        TopKCase{F32, {1, 2100000}, 128}),
    CaseName);

// A TopK of a computed value, which the Triton TopK fusion takes in. The
// producers round exactly and see at most one NaN per operation, so their bits
// do not depend on the emitter: an operation of two NaNs may return either.
struct ProducerCase {
  std::string name;
  PrimitiveType input_type;
  std::vector<int64_t> input_dims;
  // The body of the entry computation. It takes `x` and defines `y`, the
  // f32[64,1000] input of the TopK, unless `topk_dims` says otherwise.
  std::string body;
  // The producer instruction expected in the Triton TopK fusion.
  HloOpcode fused_opcode;
  std::vector<int64_t> topk_dims = {64, 1000};
  bool finite_input = false;
};

class TritonTopKProducerTest
    : public TritonTopKTestBase,
      public ::testing::WithParamInterface<ProducerCase> {};

TEST_P(TritonTopKProducerTest, FusesTheProducerAndMatchesDefaultPath) {
  const ProducerCase& c = GetParam();
  constexpr int64_t kK = 8;
  std::vector<int64_t> out_dims = c.topk_dims;
  out_dims.back() = kK;
  const std::string hlo = absl::Substitute(
      R"(
HloModule topk

max {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT m = f32[] maximum(a, b)
}

ENTRY main {
  x = $0[$1] parameter(0)
  $2
  ROOT topk = (f32[$3], s32[$3]) topk(y), k=$4, largest=true
})",
      primitive_util::LowercasePrimitiveTypeName(c.input_type),
      absl::StrJoin(c.input_dims, ","), c.body, absl::StrJoin(out_dims, ","),
      kK);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> triton_optimized,
                       GetOptimizedModule(hlo, ConfigWithTritonTopK(true)));
  EXPECT_GT(CountTritonTopKFusions(*triton_optimized, c.fused_opcode), 0)
      << triton_optimized->ToString();

  ASSERT_OK_AND_ASSIGN(
      const Literal input,
      MakeF32Input(ShapeUtil::MakeShape(F32, c.input_dims), c.finite_input)
          .Convert(c.input_type));
  ExpectSameResultWithTritonTopK(hlo, input, F32);
}

INSTANTIATE_TEST_SUITE_P(
    TritonTopKProducerTestSuite, TritonTopKProducerTest,
    ::testing::Values(
        ProducerCase{"Negate",
                     F32,
                     {64, 1000},
                     "y = f32[64,1000] negate(x)",
                     HloOpcode::kNegate},
        ProducerCase{"AddBroadcast",
                     F32,
                     {64, 1000},
                     R"(
  i = s32[1000] iota(), iota_dimension=0
  c = f32[1000] convert(i)
  b = f32[64,1000] broadcast(c), dimensions={1}
  y = f32[64,1000] add(x, b))",
                     HloOpcode::kAdd},
        ProducerCase{"ConvertFromBf16",
                     BF16,
                     {64, 1000},
                     "y = f32[64,1000] convert(x)",
                     HloOpcode::kConvert},
        // A reduction over the row, which is padded to 1024 in the tile. The
        // input is finite, so that the row maximum is not a NaN.
        ProducerCase{"SubtractRowMax",
                     F32,
                     {64, 1000},
                     R"(
  init = f32[] constant(-inf)
  m = f32[64] reduce(x, init), dimensions={1}, to_apply=max
  b = f32[64,1000] broadcast(m), dimensions={0}
  y = f32[64,1000] subtract(x, b))",
                     HloOpcode::kReduce,
                     {64, 1000},
                     /*finite_input=*/true},
        ProducerCase{"Transpose",
                     F32,
                     {1000, 64},
                     "y = f32[64,1000] transpose(x), dimensions={1,0}",
                     HloOpcode::kTranspose},
        // The producer and the padding of a split row go into the chunk TopK.
        ProducerCase{"NegateLongRow",
                     F32,
                     {4, 100003},
                     "y = f32[4,100003] negate(x)",
                     HloOpcode::kNegate,
                     {4, 100003}}),
    [](const ::testing::TestParamInfo<ProducerCase>& info) {
      return info.param.name;
    });

}  // namespace
}  // namespace gpu
}  // namespace xla
