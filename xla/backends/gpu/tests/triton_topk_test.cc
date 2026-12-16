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
#include "xla/backends/gpu/tests/hlo_pjrt_gpu_test_base.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/primitive_util.h"
#include "xla/service/gpu/backend_configs.pb.h"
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

bool HasTritonTopKFusion(const HloModule& module) {
  for (const HloComputation* computation : module.computations()) {
    for (const HloInstruction* instr : computation->instructions()) {
      if (instr->opcode() != HloOpcode::kFusion) {
        continue;
      }
      auto config = instr->backend_config<GpuBackendConfig>();
      if (config.ok() && config->fusion_backend_config().kind() == "__triton" &&
          absl::c_any_of(
              instr->fused_instructions_computation()->instructions(),
              HloPredicateIsOp<HloOpcode::kTopK>)) {
        return true;
      }
    }
  }
  return false;
}

// Integers in [-8, 8] with many ties, plus quiet NaNs of both signs,
// infinities and signed zeros at row-dependent positions.
Literal MakeF32Input(const Shape& shape) {
  Literal input = Literal::Make(shape).value();
  const int64_t n = shape.dimensions().back();
  CHECK_OK(input.PopulateLinear<float>([&](int64_t i) {
    const int64_t row = i / n;
    const int64_t col = i % n;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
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

  const Shape bits_shape =
      ShapeUtil::MakeShape(c.type == BF16 ? U16 : U32, out_dims);
  ASSERT_OK_AND_ASSIGN(Literal triton_bits,
                       triton_result[0].BitcastConvert(bits_shape));
  ASSERT_TRUE(LiteralTestUtil::Equal(default_result[1], triton_result[1]));
  if (c.type == BF16) {
    // The default packed sort converts its winners through F32, which can
    // canonicalize BF16 NaNs. Check the selected input bits directly.
    ASSERT_OK_AND_ASSIGN(
        Literal input_bits,
        input.BitcastConvert(ShapeUtil::MakeShape(U16, c.dims)));
    const auto indices = default_result[1].data<int32_t>();
    const auto source = input_bits.data<uint16_t>();
    const auto values = triton_bits.data<uint16_t>();
    const int64_t n = c.dims.back();
    for (int64_t i = 0; i < ShapeUtil::ElementsIn(bits_shape); ++i) {
      ASSERT_GE(indices[i], 0);
      ASSERT_LT(indices[i], n);
      EXPECT_EQ(values[i], source[(i / c.k) * n + indices[i]]) << i;
    }
  } else {
    ASSERT_OK_AND_ASSIGN(Literal default_bits,
                         default_result[0].BitcastConvert(bits_shape));
    EXPECT_TRUE(LiteralTestUtil::Equal(default_bits, triton_bits));
  }
}

INSTANTIATE_TEST_SUITE_P(TritonTopKTestSuite, TritonTopKTest,
                         ::testing::Values(
                             // The row is padded to 1024 elements.
                             TopKCase{F32, {64, 1000}, 8},
                             TopKCase{BF16, {64, 1000}, 8},
                             // Rank 1.
                             TopKCase{F32, {1000}, 4},
                             // The longest row and the largest k.
                             TopKCase{F32, {4, 16384}, 128},
                             TopKCase{BF16, {4, 16384}, 128}),
                         CaseName);

}  // namespace
}  // namespace gpu
}  // namespace xla
