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

#include "xla/backends/gpu/autotuner/triton/origami_cost_model.h"

#include <memory>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/time/time.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/gpu/matmul_utils.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/env.h"

namespace xla::gpu {
namespace {

using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::UnorderedElementsAreArray;

se::DeviceDescription MI300X() {
  se::DeviceDescription d;
  d.set_rocm_compute_capability("gfx942:sramecc+:xnack-");
  d.set_core_count(304);
  d.set_shared_memory_per_core(65536);
  d.set_registers_per_core_limit(65536 * 4);
  d.set_l2_cache_size(4 * 1024 * 1024);
  d.set_num_accelerator_complex_dies(8);
  d.set_clock_rate_ghz(2.1);
  return d;
}

se::DeviceDescription MI350X() {
  se::DeviceDescription d = MI300X();
  d.set_rocm_compute_capability("gfx950");
  d.set_core_count(256);
  d.set_shared_memory_per_core(163840);
  return d;
}

TritonGemmConfig Config(int m, int n, int k, int stages = 2, int warps = 4) {
  TritonGemmConfig c;
  c.block_m = m;
  c.block_n = n;
  c.block_k = k;
  c.num_stages = stages;
  c.num_warps = warps;
  c.num_ctas = 1;
  return c;
}

class OrigamiDotCostModelTest : public HloHardwareIndependentTestBase {
 protected:
  const HloDotInstruction* ParseDot(absl::string_view hlo) {
    module_ = ParseAndReturnVerifiedModule(hlo).value();
    for (HloInstruction* instr : module_->entry_computation()->instructions()) {
      if (instr->opcode() == HloOpcode::kDot) {
        return Cast<HloDotInstruction>(instr);
      }
    }
    return nullptr;
  }

  std::unique_ptr<VerifiedHloModule> module_;
};

constexpr absl::string_view kBf16Gemm = R"(
HloModule m
ENTRY e {
  a = bf16[4096,4096]{1,0} parameter(0)
  b = bf16[4096,4096]{1,0} parameter(1)
  ROOT d = bf16[4096,4096]{1,0} dot(a, b),
      lhs_contracting_dims={1}, rhs_contracting_dims={0}
})";

constexpr absl::string_view kF32Gemm = R"(
HloModule m
ENTRY e {
  a = f32[1024,1024]{1,0} parameter(0)
  b = f32[1024,1024]{1,0} parameter(1)
  ROOT d = f32[1024,1024]{1,0} dot(a, b),
      lhs_contracting_dims={1}, rhs_contracting_dims={0}
})";

TEST_F(OrigamiDotCostModelTest, CreateSucceedsWithoutGpu) {
  TF_ASSERT_OK_AND_ASSIGN(auto model, OrigamiDotCostModel::Create(MI300X()));
  EXPECT_NE(model, nullptr);
}

TEST_F(OrigamiDotCostModelTest, CreateRejectsUnknownArch) {
  se::DeviceDescription d = MI300X();
  d.set_rocm_compute_capability("gfx1234");
  EXPECT_EQ(OrigamiDotCostModel::Create(d).status().code(),
            absl::StatusCode::kUnimplemented);
}

TEST_F(OrigamiDotCostModelTest, CreateRejectsIncompleteDeviceDescription) {
  se::DeviceDescription d = MI300X();
  d.set_clock_rate_ghz(0);
  EXPECT_EQ(OrigamiDotCostModel::Create(d).status().code(),
            absl::StatusCode::kFailedPrecondition);
}

TEST_F(OrigamiDotCostModelTest, EstimatesAreFiniteAndOrdered) {
  TF_ASSERT_OK_AND_ASSIGN(auto model, OrigamiDotCostModel::Create(MI300X()));
  // The 256x256 tile needs 8 warps to stay under the accumulator VGPR limit.
  std::vector<TritonGemmConfig> configs = {
      Config(256, 256, 64, /*stages=*/2, /*warps=*/8), Config(128, 128, 64),
      Config(32, 32, 32)};
  TF_ASSERT_OK_AND_ASSIGN(
      auto estimates, model->EstimateRunTimes(ParseDot(kBf16Gemm), configs));
  ASSERT_THAT(estimates, Not(IsEmpty()));
  for (const auto& [config, duration] : estimates) {
    EXPECT_GT(duration, absl::ZeroDuration());
  }
  // A large square GEMM should prefer the larger tile.
  if (estimates.contains(configs[0]) && estimates.contains(configs[2])) {
    EXPECT_LT(estimates.at(configs[0]), estimates.at(configs[2]));
  }
}

TEST_F(OrigamiDotCostModelTest, IgnoresOrigamiEnvironmentVariables) {
  // Origami reads these on first use; cache keys do not cover them.
  std::vector<TritonGemmConfig> configs = {Config(128, 128, 64, 2, 4),
                                           Config(64, 64, 32, 2, 4),
                                           Config(32, 32, 32, 2, 4)};
  TF_ASSERT_OK_AND_ASSIGN(auto clean, OrigamiDotCostModel::Create(MI300X()));
  TF_ASSERT_OK_AND_ASSIGN(
      auto before, clean->EstimateRunTimes(ParseDot(kBf16Gemm), configs));

  tsl::setenv("ANALYTICAL_GEMM_HEURISTICS_VARIANCE", "0.5", /*overwrite=*/1);
  tsl::setenv("ANALYTICAL_GEMM_PICK", "128x128x64", /*overwrite=*/1);
  absl::Cleanup restore = [] {
    tsl::unsetenv("ANALYTICAL_GEMM_HEURISTICS_VARIANCE");
    tsl::unsetenv("ANALYTICAL_GEMM_PICK");
  };

  TF_ASSERT_OK_AND_ASSIGN(auto dirty, OrigamiDotCostModel::Create(MI300X()));
  TF_ASSERT_OK_AND_ASSIGN(
      auto after, dirty->EstimateRunTimes(ParseDot(kBf16Gemm), configs));
  EXPECT_EQ(before, after);
}

TEST_F(OrigamiDotCostModelTest, NumWarpsReachesOrigamiThroughWaveGroup) {
  // Origami prices each wave's share of the macrotile as mt / wave_group, so
  // num_warps must change the estimate once it is mapped onto one.
  TF_ASSERT_OK_AND_ASSIGN(auto model, OrigamiDotCostModel::Create(MI300X()));
  std::vector<TritonGemmConfig> configs = {
      Config(128, 128, 64, /*stages=*/2, /*warps=*/4),
      Config(128, 128, 64, /*stages=*/2, /*warps=*/8)};
  TF_ASSERT_OK_AND_ASSIGN(
      auto estimates,
      model->EstimateRunTimes(ParseDot(kBf16Gemm), configs,
                              {/*pin_occupancy=*/true,
                               /*no_tensile_params=*/false}));
  ASSERT_EQ(estimates.size(), 2);
  // Well clear of the 1ns rank offset, which separates any two distinct
  // inputs whether or not the model told them apart.
  EXPECT_GT(absl::AbsDuration(estimates.at(configs[0]) -
                              estimates.at(configs[1])),
            absl::Nanoseconds(10));
}

TEST_F(OrigamiDotCostModelTest, ByDefaultKnobsDoNotChangeTheEstimate) {
  // The shipped configuration matches tritonBLAS: occupancy pinned, no wave
  // group, so neither num_stages nor num_warps reaches the model.
  TF_ASSERT_OK_AND_ASSIGN(auto model, OrigamiDotCostModel::Create(MI300X()));
  std::vector<TritonGemmConfig> configs = {
      Config(128, 128, 64, /*stages=*/2, /*warps=*/4),
      Config(128, 128, 64, /*stages=*/3, /*warps=*/8)};
  TF_ASSERT_OK_AND_ASSIGN(
      auto estimates, model->EstimateRunTimes(ParseDot(kBf16Gemm), configs));
  ASSERT_EQ(estimates.size(), 2);
  EXPECT_LT(absl::AbsDuration(estimates.at(configs[0]) -
                              estimates.at(configs[1])),
            absl::Nanoseconds(10));
}

TEST_F(OrigamiDotCostModelTest, ExcessWarpsDoNotLookFaster) {
  // A 64x8 tile holds 4 MFMA tiles, so w8 cannot beat w4: the extra waves have
  // no instruction tile. Without a cap Origami divides the macrotile by 8 and
  // prices half an instruction per wave, making w8 look twice as fast. Only
  // the derived form builds a wave group at all.
  TF_ASSERT_OK_AND_ASSIGN(auto model, OrigamiDotCostModel::Create(MI300X()));
  std::vector<TritonGemmConfig> configs = {
      Config(64, 8, 128, /*stages=*/1, /*warps=*/4),
      Config(64, 8, 128, /*stages=*/1, /*warps=*/8)};
  TF_ASSERT_OK_AND_ASSIGN(
      auto estimates, model->EstimateRunTimes(ParseDot(kBf16Gemm), configs,
                                              {/*pin_occupancy=*/true,
                                               /*no_tensile_params=*/false}));
  ASSERT_EQ(estimates.size(), 2);
  // One Origami rank, so only the knob tiebreak separates them.
  EXPECT_LT(
      absl::AbsDuration(estimates.at(configs[0]) - estimates.at(configs[1])),
      absl::Nanoseconds(4));
}

TEST_F(OrigamiDotCostModelTest, WavesPerEuBoundsOccupancy) {
  // waves_per_eu only lowers occupancy, which only raises compute latency.
  TF_ASSERT_OK_AND_ASSIGN(auto model, OrigamiDotCostModel::Create(MI300X()));
  TritonGemmConfig free = Config(64, 64, 32, /*stages=*/2, /*warps=*/4);
  TritonGemmConfig pinned = free;
  pinned.waves_per_eu = 1;
  std::vector<TritonGemmConfig> configs = {free, pinned};
  TF_ASSERT_OK_AND_ASSIGN(
      auto estimates, model->EstimateRunTimes(ParseDot(kBf16Gemm), configs));
  ASSERT_EQ(estimates.size(), 2);
  EXPECT_GE(estimates.at(pinned), estimates.at(free));
}

TEST_F(OrigamiDotCostModelTest, LargeAccumulatorLimitsOccupancy) {
  // 256x256 over 8 warps is 128 VGPRs per lane: register-bound, not LDS.
  TF_ASSERT_OK_AND_ASSIGN(auto model, OrigamiDotCostModel::Create(MI350X()));
  std::vector<TritonGemmConfig> configs = {
      Config(256, 256, 32, /*stages=*/2, /*warps=*/8),
      Config(64, 64, 32, /*stages=*/2, /*warps=*/8)};
  TF_ASSERT_OK_AND_ASSIGN(
      auto estimates, model->EstimateRunTimes(ParseDot(kBf16Gemm), configs));
  EXPECT_THAT(estimates, Not(IsEmpty()));
}

TEST_F(OrigamiDotCostModelTest, CapsConfigsPerOrigamiInput) {
  // Four configs, one Origami input: same tile, stages, warps. They differ
  // only in knobs it cannot see, so most of them are not worth offering.
  TF_ASSERT_OK_AND_ASSIGN(auto model, OrigamiDotCostModel::Create(MI300X()));
  TritonGemmConfig base = Config(128, 128, 64, /*stages=*/2, /*warps=*/8);
  TritonGemmConfig tma = base;
  tma.is_tma_allowed = true;
  TritonGemmConfig ws = base;
  ws.is_warp_specialization_allowed = true;
  TritonGemmConfig mfma = base;
  mfma.mfma_size = 16;  // same as the 0 spelling once resolved
  std::vector<TritonGemmConfig> configs = {base, tma, ws, mfma};

  TF_ASSERT_OK_AND_ASSIGN(
      auto estimates, model->EstimateRunTimes(ParseDot(kBf16Gemm), configs));
  EXPECT_EQ(estimates.size(), 3);
  // The tritonBLAS knobs take one of the slots.
  EXPECT_TRUE(estimates.contains(base));
}

TEST_F(OrigamiDotCostModelTest, PrefersTritonBlasKnobsWithinATie) {
  // Same tile, same occupancy, same wave group: Origami cannot separate these,
  // so the tritonBLAS pinning decides, by less than any real difference.
  TF_ASSERT_OK_AND_ASSIGN(auto model, OrigamiDotCostModel::Create(MI300X()));
  TritonGemmConfig pinned = Config(128, 128, 64, /*stages=*/2, /*warps=*/8);
  TritonGemmConfig other = pinned;
  other.is_tma_allowed = true;
  std::vector<TritonGemmConfig> configs = {other, pinned};
  TF_ASSERT_OK_AND_ASSIGN(
      auto estimates, model->EstimateRunTimes(ParseDot(kBf16Gemm), configs));
  ASSERT_EQ(estimates.size(), 2);
  EXPECT_LT(estimates.at(pinned), estimates.at(other));
  EXPECT_LT(estimates.at(other) - estimates.at(pinned), absl::Nanoseconds(10));
}

TEST_F(OrigamiDotCostModelTest, SlotsSpanDifferentNumStages) {
  // A tile's slots are worth more on different num_stages than on several
  // spellings of one: Origami cannot rank that knob under the shipped
  // defaults, and it is the one the emitter is most sensitive to.
  TF_ASSERT_OK_AND_ASSIGN(auto model, OrigamiDotCostModel::Create(MI300X()));
  TritonGemmConfig pinned = Config(128, 128, 64, /*stages=*/2, /*warps=*/8);
  TritonGemmConfig near_dup = Config(128, 128, 64, /*stages=*/2, /*warps=*/4);
  TritonGemmConfig stage1 = Config(128, 128, 64, /*stages=*/1, /*warps=*/8);
  TritonGemmConfig stage3 = Config(128, 128, 64, /*stages=*/3, /*warps=*/8);
  std::vector<TritonGemmConfig> configs = {pinned, near_dup, stage1, stage3};

  TF_ASSERT_OK_AND_ASSIGN(
      auto estimates, model->EstimateRunTimes(ParseDot(kBf16Gemm), configs));
  ASSERT_EQ(estimates.size(), 3);
  EXPECT_TRUE(estimates.contains(pinned));
  EXPECT_TRUE(estimates.contains(stage1));
  EXPECT_TRUE(estimates.contains(stage3));
  EXPECT_FALSE(estimates.contains(near_dup));
}

TEST_F(OrigamiDotCostModelTest, NearestKnobsWinTheSlotsWhenThePinIsAbsent) {
  // The pinned config is not in the set, so the slots go to the configs
  // closest to it rather than to whichever came first.
  TF_ASSERT_OK_AND_ASSIGN(auto model, OrigamiDotCostModel::Create(MI300X()));
  TritonGemmConfig farthest = Config(128, 128, 64, /*stages=*/3, /*warps=*/4);
  farthest.waves_per_eu = 2;
  farthest.is_tma_allowed = true;
  TritonGemmConfig far = Config(128, 128, 64, /*stages=*/3, /*warps=*/4);
  far.waves_per_eu = 2;
  TritonGemmConfig near = Config(128, 128, 64, /*stages=*/2, /*warps=*/8);
  near.waves_per_eu = 2;
  TritonGemmConfig middle = Config(128, 128, 64, /*stages=*/3, /*warps=*/4);
  std::vector<TritonGemmConfig> configs = {farthest, far, near, middle};

  TF_ASSERT_OK_AND_ASSIGN(
      auto estimates, model->EstimateRunTimes(ParseDot(kBf16Gemm), configs));
  ASSERT_EQ(estimates.size(), 3);
  EXPECT_FALSE(estimates.contains(farthest));
  EXPECT_LT(estimates.at(near), estimates.at(middle));
}

TEST_F(OrigamiDotCostModelTest, NumStagesReachesOrigamiThroughOccupancy) {
  // 32KB at 2 stages, 64KB at 3: on MI300's 64KB LDS that is 2 resident
  // workgroups per CU versus 1. Origami sees only the derived occupancy.
  TF_ASSERT_OK_AND_ASSIGN(auto model, OrigamiDotCostModel::Create(MI300X()));
  std::vector<TritonGemmConfig> configs = {
      Config(128, 128, 64, /*stages=*/2, /*warps=*/4),
      Config(128, 128, 64, /*stages=*/3, /*warps=*/4)};
  TF_ASSERT_OK_AND_ASSIGN(
      auto estimates,
      model->EstimateRunTimes(ParseDot(kBf16Gemm), configs,
                              {/*pin_occupancy=*/false,
                               /*no_tensile_params=*/true}));
  ASSERT_EQ(estimates.size(), 2);
  EXPECT_LT(estimates.at(configs[0]), estimates.at(configs[1]));
}

TEST_F(OrigamiDotCostModelTest, PricesTilesNarrowerThanTheMfmaInstruction) {
  // block_n=8 is below every MFMA's N. Such configs win on skinny-N GEMMs, so
  // they must be priced at the instruction footprint, not dropped.
  TF_ASSERT_OK_AND_ASSIGN(auto model, OrigamiDotCostModel::Create(MI300X()));
  std::vector<TritonGemmConfig> configs = {Config(32, 8, 256, /*stages=*/2)};
  TF_ASSERT_OK_AND_ASSIGN(
      auto estimates, model->EstimateRunTimes(ParseDot(kBf16Gemm), configs));
  EXPECT_THAT(estimates, Not(IsEmpty()));
}

TEST_F(OrigamiDotCostModelTest, DropsConfigsExceedingTritonSharedMemory) {
  TF_ASSERT_OK_AND_ASSIGN(auto model, OrigamiDotCostModel::Create(MI300X()));
  // 8 warps so the accumulator VGPR limit does not reject it first.
  std::vector<TritonGemmConfig> configs = {
      Config(256, 256, 256, /*stages=*/4, /*warps=*/8),
      Config(64, 64, 32, /*stages=*/2)};
  TF_ASSERT_OK_AND_ASSIGN(
      auto estimates, model->EstimateRunTimes(ParseDot(kBf16Gemm), configs));
  EXPECT_EQ(estimates.size(), 1);
  EXPECT_FALSE(estimates.contains(configs[0]));
}

TEST_F(OrigamiDotCostModelTest, PricesF32Gemm) {
  TF_ASSERT_OK_AND_ASSIGN(auto model, OrigamiDotCostModel::Create(MI300X()));
  std::vector<TritonGemmConfig> configs = {Config(128, 128, 32, 2, 4),
                                           Config(64, 64, 32, 2, 4)};
  TF_ASSERT_OK_AND_ASSIGN(auto estimates,
                          model->EstimateRunTimes(ParseDot(kF32Gemm), configs));
  EXPECT_EQ(estimates.size(), 2);
}

TEST_F(OrigamiDotCostModelTest, Gfx950AcceptsLargerTilesThanGfx942) {
  // 98KB under gfx942's model, 148KB under gfx950's padded async-copy layout.
  // The small config keeps the result non-empty on both.
  std::vector<TritonGemmConfig> configs = {Config(256, 128, 64, /*stages=*/3),
                                           Config(64, 64, 32, /*stages=*/2)};
  const HloDotInstruction* dot = ParseDot(kBf16Gemm);

  TF_ASSERT_OK_AND_ASSIGN(auto mi300, OrigamiDotCostModel::Create(MI300X()));
  TF_ASSERT_OK_AND_ASSIGN(auto mi350, OrigamiDotCostModel::Create(MI350X()));
  TF_ASSERT_OK_AND_ASSIGN(auto on_300, mi300->EstimateRunTimes(dot, configs));
  TF_ASSERT_OK_AND_ASSIGN(auto on_350, mi350->EstimateRunTimes(dot, configs));

  EXPECT_FALSE(on_300.contains(configs[0]));
  EXPECT_TRUE(on_350.contains(configs[0]));
}

TEST_F(OrigamiDotCostModelTest, IsSupportedAcceptsPlainGemm) {
  EXPECT_OK(IsSupportedByOrigami(ParseDot(kBf16Gemm), MI300X()));
}

TEST_F(OrigamiDotCostModelTest, IsSupportedRejectsMultipleContractingDims) {
  constexpr absl::string_view kHlo = R"(
HloModule m
ENTRY e {
  a = bf16[16,32,64]{2,1,0} parameter(0)
  b = bf16[32,64,16]{2,1,0} parameter(1)
  ROOT d = bf16[16,16]{1,0} dot(a, b),
      lhs_contracting_dims={1,2}, rhs_contracting_dims={0,1}
})";
  EXPECT_EQ(IsSupportedByOrigami(ParseDot(kHlo), MI300X()).code(),
            absl::StatusCode::kUnimplemented);
}

TEST_F(OrigamiDotCostModelTest, IsSupportedRejectsUnmodelledDtype) {
  constexpr absl::string_view kHlo = R"(
HloModule m
ENTRY e {
  a = c64[64,64]{1,0} parameter(0)
  b = c64[64,64]{1,0} parameter(1)
  ROOT d = c64[64,64]{1,0} dot(a, b),
      lhs_contracting_dims={1}, rhs_contracting_dims={0}
})";
  EXPECT_EQ(IsSupportedByOrigami(ParseDot(kHlo), MI300X()).code(),
            absl::StatusCode::kUnimplemented);
}

TEST_F(OrigamiDotCostModelTest, FusedConvertIsPricedAtTheMemoryWidth) {
  // The rhs is read as f32 and converted, so it moves twice the bytes the
  // dot's bf16 operand suggests. Pricing it as bf16 understates the traffic.
  constexpr absl::string_view kConverted = R"(
HloModule m
ENTRY e {
  a = bf16[64,4096]{1,0} parameter(0)
  p = f32[4096,128256]{1,0} parameter(1)
  b = bf16[4096,128256]{1,0} convert(p)
  ROOT d = bf16[64,128256]{1,0} dot(a, b),
      lhs_contracting_dims={1}, rhs_contracting_dims={0}
})";
  constexpr absl::string_view kNative = R"(
HloModule m
ENTRY e {
  a = bf16[64,4096]{1,0} parameter(0)
  b = bf16[4096,128256]{1,0} parameter(1)
  ROOT d = bf16[64,128256]{1,0} dot(a, b),
      lhs_contracting_dims={1}, rhs_contracting_dims={0}
})";
  std::vector<TritonGemmConfig> configs = {Config(64, 64, 64, 2, 4)};

  TF_ASSERT_OK_AND_ASSIGN(auto model, OrigamiDotCostModel::Create(MI350X()));
  TF_ASSERT_OK_AND_ASSIGN(
      auto converted, model->EstimateRunTimes(ParseDot(kConverted), configs));
  TF_ASSERT_OK_AND_ASSIGN(auto native,
                          model->EstimateRunTimes(ParseDot(kNative), configs));
  ASSERT_EQ(converted.size(), 1);
  ASSERT_EQ(native.size(), 1);
  EXPECT_GT(converted.at(configs[0]), native.at(configs[0]));
}

TEST_F(OrigamiDotCostModelTest, DropsTilesTheEmitterCannotBuild) {
  // No tile with a dimension past 256 ever compiles, and Origami ranks the
  // large-block_k ones first on narrow dots, which left top=N with nothing.
  TF_ASSERT_OK_AND_ASSIGN(auto model, OrigamiDotCostModel::Create(MI350X()));
  std::vector<TritonGemmConfig> configs = {
      Config(32, 8, 512), Config(512, 8, 64), Config(32, 512, 64),
      Config(64, 64, 64)};
  TF_ASSERT_OK_AND_ASSIGN(
      auto estimates, model->EstimateRunTimes(ParseDot(kBf16Gemm), configs));
  ASSERT_EQ(estimates.size(), 1);
  EXPECT_TRUE(estimates.contains(configs[3]));
}

TEST_F(OrigamiDotCostModelTest, DropsConfigsThatWouldSpill) {
  // 256x128 over 2 warps is 256 accumulator VGPRs per lane; the same tile
  // over 8 warps is 64 and stays. No fusion measured had its best config at
  // or above the limit, and 85% of them fail to compile.
  TF_ASSERT_OK_AND_ASSIGN(auto model, OrigamiDotCostModel::Create(MI350X()));
  TritonGemmConfig spills = Config(256, 128, 32, /*stages=*/2, /*warps=*/2);
  TritonGemmConfig fits = Config(256, 128, 32, /*stages=*/2, /*warps=*/8);
  std::vector<TritonGemmConfig> configs = {spills, fits};

  TF_ASSERT_OK_AND_ASSIGN(
      auto estimates, model->EstimateRunTimes(ParseDot(kBf16Gemm), configs));
  ASSERT_EQ(estimates.size(), 1);
  EXPECT_TRUE(estimates.contains(fits));
}

TEST_F(OrigamiDotCostModelTest, VectorOperandIsModelledAsM1) {
  // Decode-step GEMV: the lhs has no non-contracting dim. Rejecting it fell
  // back to the XLA model silently, which top=N then ranked badly.
  constexpr absl::string_view kHlo = R"(
HloModule m
ENTRY e {
  a = bf16[4096]{0} parameter(0)
  b = bf16[4096,4096]{1,0} parameter(1)
  ROOT d = bf16[4096]{0} dot(a, b),
      lhs_contracting_dims={0}, rhs_contracting_dims={0}
})";
  const HloDotInstruction* dot = ParseDot(kHlo);
  EXPECT_OK(IsSupportedByOrigami(dot, MI300X()));
  TF_ASSERT_OK_AND_ASSIGN(auto model, OrigamiDotCostModel::Create(MI300X()));
  std::vector<TritonGemmConfig> configs = {Config(16, 64, 128),
                                           Config(32, 8, 256)};
  TF_ASSERT_OK_AND_ASSIGN(auto estimates,
                          model->EstimateRunTimes(dot, configs));
  EXPECT_EQ(estimates.size(), 2);
}

TEST_F(OrigamiDotCostModelTest, SmallBatchedProblemKeepsPartialTiles) {
  // Origami's short circuit would price every tile smaller than 128x256
  // infinite here, leaving only the whole-problem tile to offer.
  constexpr absl::string_view kHlo = R"(
HloModule m
ENTRY e {
  a = bf16[8,128,256]{2,1,0} parameter(0)
  b = bf16[8,256,256]{2,1,0} parameter(1)
  ROOT d = bf16[8,128,256]{2,1,0} dot(a, b),
      lhs_batch_dims={0}, rhs_batch_dims={0},
      lhs_contracting_dims={2}, rhs_contracting_dims={1}
})";
  TF_ASSERT_OK_AND_ASSIGN(auto model, OrigamiDotCostModel::Create(MI300X()));
  std::vector<TritonGemmConfig> configs = {Config(32, 32, 32),
                                           Config(128, 256, 32)};
  TF_ASSERT_OK_AND_ASSIGN(auto estimates,
                          model->EstimateRunTimes(ParseDot(kHlo), configs));
  EXPECT_EQ(estimates.size(), 2);
}

TEST_F(OrigamiDotCostModelTest, BatchedDotIsModelled) {
  constexpr absl::string_view kHlo = R"(
HloModule m
ENTRY e {
  a = bf16[8,1024,1024]{2,1,0} parameter(0)
  b = bf16[8,1024,1024]{2,1,0} parameter(1)
  ROOT d = bf16[8,1024,1024]{2,1,0} dot(a, b),
      lhs_batch_dims={0}, rhs_batch_dims={0},
      lhs_contracting_dims={2}, rhs_contracting_dims={1}
})";
  TF_ASSERT_OK_AND_ASSIGN(auto model, OrigamiDotCostModel::Create(MI300X()));
  std::vector<TritonGemmConfig> configs = {Config(128, 128, 64)};
  TF_ASSERT_OK_AND_ASSIGN(auto estimates,
                          model->EstimateRunTimes(ParseDot(kHlo), configs));
  EXPECT_THAT(estimates, Not(IsEmpty()));
}

}  // namespace
}  // namespace xla::gpu
