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

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/autotune_cache.pb.h"
#include "xla/backends/core/autotuner/autotuning.pb.h"
#include "xla/backends/core/autotuner/backend_config.pb.h"
#include "xla/backends/core/autotuner/backends.pb.h"
#include "xla/backends/gpu/codegen/flydsl/transforms/passes.h"
#include "xla/backends/gpu/tests/hlo_pjrt_gpu_test_base.h"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/tests/hlo_interpreter_reference_mixin.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/testing/temporary_directory.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/tsl/util/proto/proto_utils.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/path.h"
#include "tsl/platform/protobuf.h"

namespace xla::gpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AnyOf;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::SizeIs;
using ::tsl::proto_testing::EqualsProto;

// The inputs below are small integers, so every sum is exact in f32 whatever
// the order of the additions, and every kernel has to produce the same bits.
constexpr ErrorSpec kExactMatch{/*aabs=*/0, /*arel=*/0};

constexpr char kFlyDslKind[] = "__flydsl";

// C[m,n] = A[m,k] * B[k,n] as a JAX program hands it to XLA: a plain dot,
// which no pass has touched.
std::string Matmul(int64_t m, int64_t k, int64_t n) {
  return absl::Substitute(R"(
HloModule matmul_$0x$1x$2

ENTRY main {
  lhs = f32[$0,$1] parameter(0)
  rhs = f32[$1,$2] parameter(1)
  ROOT product = f32[$0,$2] dot(lhs, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})",
                          m, k, n);
}

// What the autotuner measured for the candidates of one backend.
struct BackendTimes {
  int num_timed = 0;
  int num_failed = 0;
  absl::Duration fastest = absl::InfiniteDuration();
  std::string first_failure;
};

// Tests that compile plain dots with the whole GPU compiler, as the dots of a
// JAX program are compiled, with the FlyDSL autotuner backend enabled, and run
// the result on the device.
class FlyDslExecutionTest
    : public HloInterpreterReferenceMixin<HloPjRtGpuTestBase> {
 protected:
  void SetUp() override {
    const se::RocmComputeCapability* rocm_cc =
        device_description().gpu_compute_capability().rocm_compute_capability();
    if (rocm_cc == nullptr || !GetF32GemmTileUnit(*rocm_cc).has_value()) {
      GTEST_SKIP() << "FlyDSL generates no kernels for this device.";
    }
  }

  // The config of a module whose GEMM fusions may go to FlyDSL.
  HloModuleConfig ConfigWithFlyDsl() const {
    HloModuleConfig config = GetModuleConfigForTest();
    config.mutable_debug_options().set_xla_gpu_experimental_enable_flydsl(true);
    return config;
  }

  // Keeps XLA from splitting a dot along K. It does that to a dot whose output
  // is too small to keep the device busy, and what remains is a batch of dots,
  // which FlyDSL does not take.
  static void KeepDotsWhole(HloModuleConfig& config) {
    config.mutable_debug_options().set_xla_gpu_experimental_force_split_k(1);
  }

  // Leaves `backends` as the only ones that may take a GEMM fusion.
  // NATIVE_EMITTER is for the other fusions of a module.
  static void EnableOnly(HloModuleConfig& config,
                         std::initializer_list<autotuner::Backend> backends) {
    DebugOptions& debug_options = config.mutable_debug_options();
    debug_options.clear_xla_config_assigner_backends();
    for (autotuner::Backend backend : backends) {
      debug_options.add_xla_config_assigner_backends(backend);
    }
    debug_options.add_xla_config_assigner_backends(
        autotuner::Backend::NATIVE_EMITTER);
  }

  // The configs of the fusions of the entry computation of `module`, in the
  // order in which they run.
  static absl::StatusOr<std::vector<FusionBackendConfig>> FusionConfigs(
      const HloModule& module) {
    std::vector<FusionBackendConfig> configs;
    for (const HloInstruction* instr :
         module.entry_computation()->MakeInstructionPostOrder()) {
      if (instr->opcode() != HloOpcode::kFusion) {
        continue;
      }
      ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_config,
                            instr->backend_config<GpuBackendConfig>());
      configs.push_back(gpu_config.fusion_backend_config());
    }
    return configs;
  }

  // The tilings of the FlyDSL fusions of `module`, in the order in which they
  // run.
  static absl::StatusOr<std::vector<xtile::BlockLevelFusionConfig>>
  FlyDslTilings(const HloModule& module) {
    ABSL_ASSIGN_OR_RETURN(std::vector<FusionBackendConfig> configs,
                          FusionConfigs(module));
    std::vector<xtile::BlockLevelFusionConfig> tilings;
    for (const FusionBackendConfig& config : configs) {
      if (config.kind() == kFlyDslKind) {
        tilings.push_back(config.block_level_fusion_config());
      }
    }
    return tilings;
  }

  // One matrix of random small integers per parameter of `module`. They are
  // random so that a tile that is read from or written to the wrong place
  // cannot go unnoticed.
  static std::vector<Literal> IntegerArguments(const HloModule& module) {
    std::minstd_rand generator(/*seed=*/20261211);
    std::uniform_int_distribution<int> distribution(-8, 8);
    std::vector<Literal> arguments;
    for (const HloInstruction* parameter :
         module.entry_computation()->parameter_instructions()) {
      Literal literal(parameter->shape());
      CHECK_OK(literal.Populate<float>([&](absl::Span<const int64_t>) {
        return static_cast<float>(distribution(generator));
      }));
      arguments.push_back(std::move(literal));
    }
    return arguments;
  }

  // Runs the compiled `module` on the device and compares its result, bit for
  // bit, with what the HLO interpreter computes for the same module.
  ::testing::AssertionResult RunAndCompareWithInterpreter(
      std::unique_ptr<HloModule> module) {
    const std::vector<Literal> arguments = IntegerArguments(*module);
    return RunAndCompareNoHloPasses(
        std::move(module), LiteralUtil::MakePointers(arguments), kExactMatch);
  }

  // Runs the compiled `module` on the device and compares its result, bit for
  // bit, with what XLA computes for `hlo` when FlyDSL is off. For the products
  // that take the interpreter too long.
  ::testing::AssertionResult RunAndCompareWithXlaWithoutFlyDsl(
      absl::string_view hlo, std::unique_ptr<HloModule> module) {
    absl::StatusOr<std::unique_ptr<HloModule>> reference =
        GetOptimizedModule(hlo, GetModuleConfigForTest());
    if (!reference.ok()) {
      return ::testing::AssertionFailure() << reference.status();
    }
    absl::StatusOr<std::vector<xtile::BlockLevelFusionConfig>> tilings =
        FlyDslTilings(**reference);
    if (!tilings.ok() || !tilings->empty()) {
      return ::testing::AssertionFailure()
             << "The reference is compiled by FlyDSL too.";
    }
    const std::vector<Literal> arguments = IntegerArguments(*module);
    return RunAndCompareTwoModules(std::move(module), std::move(*reference),
                                   LiteralUtil::MakePointers(arguments),
                                   kExactMatch, /*run_hlo_passes=*/false);
  }

  // Compiles `hlo` with `config` and returns what the autotuner logged while
  // it did: every candidate that it timed or dropped.
  absl::StatusOr<autotuner::AllRawConfigProfiles> GetAutotunerLog(
      absl::string_view hlo, HloModuleConfig config,
      std::unique_ptr<HloModule>* optimized_module) {
    ABSL_ASSIGN_OR_RETURN(
        tsl::testing::TemporaryDirectory directory,
        tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
    const std::string path =
        tsl::io::JoinPath(directory.path(), "autotuner_log.textproto");
    config.mutable_debug_options().set_xla_dump_autotune_logs_to(path);
    ABSL_ASSIGN_OR_RETURN(*optimized_module, GetOptimizedModule(hlo, config));

    std::string text;
    ABSL_RETURN_IF_ERROR(
        tsl::ReadFileToString(tsl::Env::Default(), path, &text));
    autotuner::AllRawConfigProfiles log;
    if (!tsl::protobuf::TextFormat::ParseFromString(text, &log)) {
      return absl::InternalError(
          absl::StrCat("Cannot parse the autotuner log:\n", text));
    }
    return log;
  }

  // What the log says about each backend that had a candidate for an
  // instruction.
  static std::map<std::string, BackendTimes> TimesByBackend(
      const autotuner::InstructionRawConfigProfiles& profiles) {
    std::map<std::string, BackendTimes> times;
    for (const autotuner::ConfigProfile& profile : profiles.config_profiles()) {
      BackendTimes& backend =
          times[autotuner::Backend_Name(profile.config().backend())];
      ++backend.num_timed;
      backend.fastest =
          std::min(backend.fastest,
                   tsl::proto_utils::FromDurationProto(profile.run_time()));
    }
    for (const autotuner::FailedConfigs& failed : profiles.failed_configs()) {
      BackendTimes& backend =
          times[autotuner::Backend_Name(failed.config().backend())];
      if (backend.num_failed++ == 0) {
        backend.first_failure = absl::StrCat(
            autotuner::FailedConfigs::FailureKind_Name(failed.kind()), ": ",
            failed.message());
      }
    }
    return times;
  }
};

// With FlyDSL as the only backend for GEMM fusions, the dot of the program
// ends up as one FlyDSL fusion and the kernel computes the product.
TEST_F(FlyDslExecutionTest, CompilesAPlainDotToAFlyDslKernel) {
  HloModuleConfig config = ConfigWithFlyDsl();
  EnableOnly(config, {autotuner::Backend::FLYDSL});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       GetOptimizedModule(Matmul(128, 40, 192), config));

  ASSERT_OK_AND_ASSIGN(std::vector<FusionBackendConfig> fusions,
                       FusionConfigs(*module));
  ASSERT_THAT(fusions, SizeIs(1)) << module->ToString();
  EXPECT_EQ(fusions[0].kind(), kFlyDslKind) << module->ToString();
  // The autotuner timed the tilings of this product and kept one. 40 of K
  // take tiles of up to 32, which need not divide it.
  const xtile::BlockLevelFusionConfig& tiling =
      fusions[0].block_level_fusion_config();
  ASSERT_THAT(tiling.output_tiles(), SizeIs(1));
  EXPECT_THAT(tiling.output_tiles(0).sizes(),
              ElementsAre(AnyOf(32, 64, 128), AnyOf(32, 64)));
  EXPECT_THAT(tiling.sequential_tile_sizes(),
              ElementsAre(AnyOf(4, 8, 16, 32)));

  EXPECT_TRUE(RunAndCompareWithInterpreter(std::move(module)));
}

// The flag is off unless it is set, and without it the backend takes nothing,
// even if it is the only one that is listed.
TEST_F(FlyDslExecutionTest, TakesNothingUnlessItsFlagIsSet) {
  const std::string hlo = Matmul(128, 48, 64);
  HloModuleConfig config = GetModuleConfigForTest();
  ASSERT_FALSE(config.debug_options().xla_gpu_experimental_enable_flydsl());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       GetOptimizedModule(hlo, config));
  EXPECT_THAT(FlyDslTilings(*module), IsOkAndHolds(IsEmpty()))
      << module->ToString();

  EnableOnly(config, {autotuner::Backend::FLYDSL});
  EXPECT_THAT(GetOptimizedModule(hlo, config),
              StatusIs(absl::StatusCode::kNotFound,
                       HasSubstr("No supported configs found")));

  // The same list with the flag set compiles.
  config.mutable_debug_options().set_xla_gpu_experimental_enable_flydsl(true);
  ASSERT_OK_AND_ASSIGN(module, GetOptimizedModule(hlo, config));
  EXPECT_THAT(FlyDslTilings(*module), IsOkAndHolds(SizeIs(1)))
      << module->ToString();
}

// With every backend enabled, the autotuner compiles the FlyDSL kernels next
// to Triton's and the BLAS library's, times them all on the device and checks
// what each one computed. Whichever wins, the product is right.
TEST_F(FlyDslExecutionTest, IsTimedAgainstTritonAndTheBlasLibrary) {
  const std::string hlo = Matmul(1024, 1024, 1024);
  std::unique_ptr<HloModule> module;
  ASSERT_OK_AND_ASSIGN(autotuner::AllRawConfigProfiles log,
                       GetAutotunerLog(hlo, ConfigWithFlyDsl(), &module));

  ASSERT_THAT(log.instruction_profiles(), SizeIs(1));
  for (const autotuner::ConfigProfile& profile :
       log.instruction_profiles(0).config_profiles()) {
    if (profile.config().backend() != autotuner::Backend::FLYDSL) {
      continue;
    }
    const FlyDslGemmConfig& tiling =
        profile.config().backend_config().flydsl_gemm();
    LOG(INFO) << "Autotuner, f32 1024x1024x1024: FLYDSL tiling "
              << tiling.tile_m() << "x" << tiling.tile_n() << "x"
              << tiling.tile_k() << " "
              << FlyDslGemmConfig::LoadPath_Name(tiling.load_path()) << " took "
              << tsl::proto_utils::FromDurationProto(profile.run_time());
  }
  const std::map<std::string, BackendTimes> times =
      TimesByBackend(log.instruction_profiles(0));
  for (const auto& [backend, backend_times] : times) {
    LOG(INFO) << "Autotuner, f32 1024x1024x1024: " << backend << " timed "
              << backend_times.num_timed << " configs, fastest "
              << backend_times.fastest << "; dropped "
              << backend_times.num_failed << " " << backend_times.first_failure;
  }
  ASSERT_OK_AND_ASSIGN(std::vector<FusionBackendConfig> fusions,
                       FusionConfigs(*module));
  LOG(INFO) << "Autotuner, f32 1024x1024x1024: chose "
            << (fusions.empty()
                    ? "a library call"
                    : absl::StrCat("a fusion of kind ", fusions[0].kind()));

  for (absl::string_view backend : {"FLYDSL", "TRITON", "HIPBLASLT_FISSION"}) {
    SCOPED_TRACE(backend);
    auto it = times.find(std::string(backend));
    ASSERT_NE(it, times.end());
    EXPECT_GT(it->second.num_timed, 0);
    EXPECT_LT(it->second.fastest, absl::InfiniteDuration());
  }
  // Every kernel that FlyDSL offered compiled, ran, and computed what the
  // reference backend computed: four tile sizes for M and for N, five for K,
  // and three load paths for the three tile sizes of K that are 16 or more.
  EXPECT_EQ(times.at("FLYDSL").num_timed, 4 * 4 * 2 + 3 * 4 * 4 * 3);
  EXPECT_EQ(times.at("FLYDSL").num_failed, 0)
      << times.at("FLYDSL").first_failure;

  EXPECT_TRUE(RunAndCompareWithXlaWithoutFlyDsl(hlo, std::move(module)));
}

// The autotuner can be told to take FlyDSL whenever it has a kernel that
// works, also where another backend is faster.
TEST_F(FlyDslExecutionTest, IsChosenWhenItIsThePreferredBackend) {
  const std::string hlo = Matmul(512, 256, 384);
  HloModuleConfig config = ConfigWithFlyDsl();
  config.mutable_debug_options().set_xla_autotuner_preferred_backend(
      autotuner::Backend::FLYDSL);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       GetOptimizedModule(hlo, config));
  EXPECT_THAT(FlyDslTilings(*module), IsOkAndHolds(SizeIs(1)))
      << module->ToString();
  EXPECT_TRUE(RunAndCompareWithXlaWithoutFlyDsl(hlo, std::move(module)));
}

// The autotuner keeps what it chose in its cache. A later compilation of the
// same product takes the tiling from there, without timing anything again.
TEST_F(FlyDslExecutionTest, IsReusedFromTheAutotunerCache) {
  const std::string hlo = Matmul(256, 32, 256);
  HloModuleConfig config = ConfigWithFlyDsl();
  config.mutable_debug_options().set_xla_autotuner_preferred_backend(
      autotuner::Backend::FLYDSL);

  // Nothing is in the cache yet, which a compilation that may not autotune
  // reports.
  config.mutable_debug_options().set_xla_fail_on_autotune_cache_miss(true);
  EXPECT_THAT(GetOptimizedModule(hlo, config),
              StatusIs(absl::StatusCode::kNotFound,
                       HasSubstr("No cached config found")));

  config.mutable_debug_options().set_xla_fail_on_autotune_cache_miss(false);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> autotuned,
                       GetOptimizedModule(hlo, config));
  ASSERT_OK_AND_ASSIGN(std::vector<xtile::BlockLevelFusionConfig> chosen,
                       FlyDslTilings(*autotuned));
  ASSERT_THAT(chosen, SizeIs(1)) << autotuned->ToString();

  config.mutable_debug_options().set_xla_fail_on_autotune_cache_miss(true);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> cached,
                       GetOptimizedModule(hlo, config));
  EXPECT_THAT(FlyDslTilings(*cached),
              IsOkAndHolds(ElementsAre(EqualsProto(chosen[0]))))
      << cached->ToString();
  EXPECT_TRUE(RunAndCompareWithXlaWithoutFlyDsl(hlo, std::move(cached)));
}

// A tiling can be dictated, which skips the autotuner.
TEST_F(FlyDslExecutionTest, CompilesWithAForcedTiling) {
  HloModuleConfig config = ConfigWithFlyDsl();
  config.mutable_debug_options().set_xla_force_config(R"pb(
    backend: FLYDSL
    backend_config { flydsl_gemm { tile_m: 64 tile_n: 32 tile_k: 8 } }
  )pb");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       GetOptimizedModule(Matmul(192, 24, 96), config));
  ASSERT_OK_AND_ASSIGN(std::vector<xtile::BlockLevelFusionConfig> tilings,
                       FlyDslTilings(*module));
  ASSERT_THAT(tilings, SizeIs(1)) << module->ToString();
  EXPECT_THAT(tilings[0], EqualsProto(R"pb(
                output_tiles { sizes: 64 sizes: 32 }
                sequential_tile_sizes: 8
              )pb"));
  EXPECT_TRUE(RunAndCompareWithInterpreter(std::move(module)));
}

// Tiles of the output need not divide it: 192 is not a multiple of 128 and 96
// not of 64. The last tile along M and along N is moved back inside, and the
// product is the same.
TEST_F(FlyDslExecutionTest, CompilesWithAForcedTilingThatDoesNotDivideC) {
  HloModuleConfig config = ConfigWithFlyDsl();
  config.mutable_debug_options().set_xla_force_config(R"pb(
    backend: FLYDSL
    backend_config { flydsl_gemm { tile_m: 128 tile_n: 64 tile_k: 8 } }
  )pb");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       GetOptimizedModule(Matmul(192, 24, 96), config));
  ASSERT_OK_AND_ASSIGN(std::vector<xtile::BlockLevelFusionConfig> tilings,
                       FlyDslTilings(*module));
  ASSERT_THAT(tilings, SizeIs(1)) << module->ToString();
  EXPECT_THAT(tilings[0], EqualsProto(R"pb(
                output_tiles { sizes: 128 sizes: 64 }
                sequential_tile_sizes: 8
              )pb"));
  EXPECT_TRUE(RunAndCompareWithInterpreter(std::move(module)));
}

// Nor need the tile of K divide K. 24 leaves 8 after a tile of 16, two matrix
// instructions; 22 leaves 6, one matrix instruction and a half. The kernel
// multiplies them after its loop.
TEST_F(FlyDslExecutionTest, CompilesWithAForcedTilingThatDoesNotDivideK) {
  HloModuleConfig config = ConfigWithFlyDsl();
  config.mutable_debug_options().set_xla_force_config(R"pb(
    backend: FLYDSL
    backend_config { flydsl_gemm { tile_m: 64 tile_n: 32 tile_k: 16 } }
  )pb");
  for (int64_t k : {24, 22}) {
    SCOPED_TRACE(absl::StrCat("k=", k));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         GetOptimizedModule(Matmul(192, k, 96), config));
    ASSERT_OK_AND_ASSIGN(std::vector<xtile::BlockLevelFusionConfig> tilings,
                         FlyDslTilings(*module));
    ASSERT_THAT(tilings, SizeIs(1)) << module->ToString();
    EXPECT_THAT(tilings[0], EqualsProto(R"pb(
                  output_tiles { sizes: 64 sizes: 32 }
                  sequential_tile_sizes: 16
                )pb"));
    EXPECT_TRUE(RunAndCompareWithInterpreter(std::move(module)));
  }
}

// The autotuner offers, times and checks kernels for a contracted dimension
// that is no multiple of anything a kernel takes at once.
TEST_F(FlyDslExecutionTest, IsChosenForAContractedDimensionOfAnySize) {
  for (int64_t k : {42, 257}) {
    SCOPED_TRACE(absl::StrCat("k=", k));
    const std::string hlo = Matmul(256, k, 192);
    HloModuleConfig config = ConfigWithFlyDsl();
    config.mutable_debug_options().set_xla_autotuner_preferred_backend(
        autotuner::Backend::FLYDSL);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         GetOptimizedModule(hlo, config));
    EXPECT_THAT(FlyDslTilings(*module), IsOkAndHolds(SizeIs(1)))
        << module->ToString();
    EXPECT_TRUE(RunAndCompareWithXlaWithoutFlyDsl(hlo, std::move(module)));
  }
}

// A forced tiling that the lowering does not take fails the compilation with
// a message that says so, and not later with a kernel that is wrong.
TEST_F(FlyDslExecutionTest, RefusesAForcedTilingThatDoesNotFit) {
  HloModuleConfig config = ConfigWithFlyDsl();
  // The output has 96 along N, less than the tile.
  config.mutable_debug_options().set_xla_force_config(R"pb(
    backend: FLYDSL
    backend_config { flydsl_gemm { tile_m: 64 tile_n: 128 tile_k: 8 } }
  )pb");
  EXPECT_THAT(GetOptimizedModule(Matmul(192, 24, 96), config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("FlyDslBackend cannot apply")));
}

// Without autotuning nothing is timed, and a fusion gets the first config
// that compiles. FlyDSL is behind Triton there, so it only gets the fusion if
// it is alone.
TEST_F(FlyDslExecutionTest, WithoutAutotuningOnlyGetsWhatItAloneTakes) {
  const std::string hlo = Matmul(64, 16, 96);
  HloModuleConfig config = ConfigWithFlyDsl();
  config.mutable_debug_options().set_xla_gpu_autotune_level(0);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       GetOptimizedModule(hlo, config));
  EXPECT_THAT(FlyDslTilings(*module), IsOkAndHolds(IsEmpty()))
      << module->ToString();
  EXPECT_TRUE(RunAndCompareWithInterpreter(std::move(module)));

  EnableOnly(config, {autotuner::Backend::FLYDSL});
  ASSERT_OK_AND_ASSIGN(module, GetOptimizedModule(hlo, config));
  EXPECT_THAT(FlyDslTilings(*module), IsOkAndHolds(SizeIs(1)))
      << module->ToString();
  EXPECT_TRUE(RunAndCompareWithInterpreter(std::move(module)));
}

// A product that FlyDSL cannot compile goes to the other backends as if
// FlyDSL were not there, even if FlyDSL is the preferred backend.
TEST_F(FlyDslExecutionTest, LeavesWhatItCannotCompileToTheOtherBackends) {
  HloModuleConfig config = ConfigWithFlyDsl();
  config.mutable_debug_options().set_xla_autotuner_preferred_backend(
      autotuner::Backend::FLYDSL);

  struct Case {
    absl::string_view what;
    std::string hlo;
  };
  const Case cases[] = {
      {"an output that is smaller than the smallest tile", Matmul(16, 40, 100)},
      // An operation that is not plain arithmetic. The kernel would have to
      // be linked with its function.
      {"an operand that goes through a function first", R"(
HloModule floor_of_operand

ENTRY main {
  lhs = f32[128,40] parameter(0)
  rhs = f32[40,192] parameter(1)
  floor = f32[128,40] floor(lhs)
  ROOT product = f32[128,192] dot(floor, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"},
      {"a result that goes through a function before it leaves the fusion",
       R"(
HloModule floor_of_product

ENTRY main {
  lhs = f32[128,40] parameter(0)
  rhs = f32[40,192] parameter(1)
  product = f32[128,192] dot(lhs, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  ROOT floor = f32[128,192] floor(product)
})"},
      {"a batch of products", R"(
HloModule batch

ENTRY main {
  lhs = f32[2,64,32] parameter(0)
  rhs = f32[2,32,96] parameter(1)
  ROOT product = f32[2,64,96] dot(lhs, rhs),
    lhs_batch_dims={0}, rhs_batch_dims={0},
    lhs_contracting_dims={2}, rhs_contracting_dims={1}
})"},
      // The output is small and K is long, so XLA splits K in four and adds
      // up four products; see KeepDotsWhole().
      {"a product that XLA turns into a batch", Matmul(64, 128, 96)},
  };
  for (const Case& test_case : cases) {
    SCOPED_TRACE(test_case.what);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         GetOptimizedModule(test_case.hlo, config));
    EXPECT_THAT(FlyDslTilings(*module), IsOkAndHolds(IsEmpty()))
        << module->ToString();
    EXPECT_TRUE(RunAndCompareWithInterpreter(std::move(module)));
  }
}

// Two products of different sizes in one program: each gets its own kernel.
TEST_F(FlyDslExecutionTest, CompilesTwoDotsOfOneProgram) {
  constexpr absl::string_view kHlo = R"(
HloModule two_dots

ENTRY main {
  a = f32[64,32] parameter(0)
  b = f32[32,128] parameter(1)
  c = f32[96,64] parameter(2)
  d = f32[64,32] parameter(3)
  ab = f32[64,128] dot(a, b),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  cd = f32[96,32] dot(c, d),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  ROOT both = (f32[64,128], f32[96,32]) tuple(ab, cd)
})";
  HloModuleConfig config = ConfigWithFlyDsl();
  EnableOnly(config, {autotuner::Backend::FLYDSL});
  KeepDotsWhole(config);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       GetOptimizedModule(kHlo, config));
  ASSERT_OK_AND_ASSIGN(std::vector<FusionBackendConfig> fusions,
                       FusionConfigs(*module));
  ASSERT_THAT(fusions, SizeIs(2)) << module->ToString();
  EXPECT_EQ(fusions[0].kind(), kFlyDslKind);
  EXPECT_EQ(fusions[1].kind(), kFlyDslKind);
  EXPECT_TRUE(RunAndCompareWithInterpreter(std::move(module)));
}

// What XLA fuses into a product and the kernel computes with it: operations
// on every element of the result, with constants. The fusion stays one
// kernel.
TEST_F(FlyDslExecutionTest, CompilesOperationsOnTheResultIntoTheKernel) {
  constexpr absl::string_view kHlo = R"(
HloModule relu_of_scaled_product

ENTRY main {
  lhs = f32[128,40] parameter(0)
  rhs = f32[40,192] parameter(1)
  product = f32[128,192] dot(lhs, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  three = f32[] constant(3)
  threes = f32[128,192] broadcast(three), dimensions={}
  scaled = f32[128,192] multiply(product, threes)
  zero = f32[] constant(0)
  zeros = f32[128,192] broadcast(zero), dimensions={}
  ROOT relu = f32[128,192] maximum(scaled, zeros)
})";
  HloModuleConfig config = ConfigWithFlyDsl();
  EnableOnly(config, {autotuner::Backend::FLYDSL});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       GetOptimizedModule(kHlo, config));
  ASSERT_OK_AND_ASSIGN(std::vector<FusionBackendConfig> fusions,
                       FusionConfigs(*module));
  ASSERT_THAT(fusions, SizeIs(1)) << module->ToString();
  EXPECT_EQ(fusions[0].kind(), kFlyDslKind) << module->ToString();
  EXPECT_TRUE(RunAndCompareWithInterpreter(std::move(module)));
}

// The same for operations on an operand of the product, with constants: XLA
// fuses them into the product, and the kernel runs them on the tiles that it
// loads.
TEST_F(FlyDslExecutionTest, CompilesOperationsOnAnOperandIntoTheKernel) {
  constexpr absl::string_view kHlo = R"(
HloModule product_of_scaled_operand

ENTRY main {
  lhs = f32[128,40] parameter(0)
  rhs = f32[40,192] parameter(1)
  three = f32[] constant(3)
  threes = f32[128,40] broadcast(three), dimensions={}
  scaled = f32[128,40] multiply(lhs, threes)
  negated = f32[128,40] negate(scaled)
  ROOT product = f32[128,192] dot(negated, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})";
  HloModuleConfig config = ConfigWithFlyDsl();
  EnableOnly(config, {autotuner::Backend::FLYDSL});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       GetOptimizedModule(kHlo, config));
  ASSERT_OK_AND_ASSIGN(std::vector<FusionBackendConfig> fusions,
                       FusionConfigs(*module));
  ASSERT_THAT(fusions, SizeIs(1)) << module->ToString();
  EXPECT_EQ(fusions[0].kind(), kFlyDslKind) << module->ToString();
  EXPECT_TRUE(RunAndCompareWithInterpreter(std::move(module)));
}

// A dense layer, max(x * w + b, 0): XLA fuses the bias, which has one value
// for every column of the product, and the ReLU into the product, and the
// kernel computes all of it.
TEST_F(FlyDslExecutionTest, CompilesADenseLayerIntoOneKernel) {
  constexpr absl::string_view kHlo = R"(
HloModule dense_layer

ENTRY main {
  x = f32[128,40] parameter(0)
  w = f32[40,192] parameter(1)
  b = f32[192] parameter(2)
  product = f32[128,192] dot(x, w),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  bias = f32[128,192] broadcast(b), dimensions={1}
  sum = f32[128,192] add(product, bias)
  zero = f32[] constant(0)
  zeros = f32[128,192] broadcast(zero), dimensions={}
  ROOT relu = f32[128,192] maximum(sum, zeros)
})";
  HloModuleConfig config = ConfigWithFlyDsl();
  EnableOnly(config, {autotuner::Backend::FLYDSL});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       GetOptimizedModule(kHlo, config));
  ASSERT_OK_AND_ASSIGN(std::vector<FusionBackendConfig> fusions,
                       FusionConfigs(*module));
  ASSERT_THAT(fusions, SizeIs(1)) << module->ToString();
  EXPECT_EQ(fusions[0].kind(), kFlyDslKind) << module->ToString();
  EXPECT_TRUE(RunAndCompareWithInterpreter(std::move(module)));
}

// Two layers of a network: a product, a ReLU, and a product of its result.
// XLA puts the ReLU into the fusion of the first product, and FlyDSL compiles
// both fusions: the second kernel multiplies what the first one stored.
TEST_F(FlyDslExecutionTest, CompilesTheDotsOfTwoLayers) {
  constexpr absl::string_view kHlo = R"(
HloModule two_layers

ENTRY main {
  x = f32[64,32] parameter(0)
  w0 = f32[32,128] parameter(1)
  w1 = f32[128,96] parameter(2)
  zero = f32[] constant(0)
  zeros = f32[64,128] broadcast(zero), dimensions={}
  h = f32[64,128] dot(x, w0),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  relu = f32[64,128] maximum(h, zeros)
  ROOT y = f32[64,96] dot(relu, w1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})";
  HloModuleConfig config = ConfigWithFlyDsl();
  config.mutable_debug_options().set_xla_autotuner_preferred_backend(
      autotuner::Backend::FLYDSL);
  KeepDotsWhole(config);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       GetOptimizedModule(kHlo, config));
  ASSERT_OK_AND_ASSIGN(std::vector<FusionBackendConfig> fusions,
                       FusionConfigs(*module));
  ASSERT_THAT(fusions, SizeIs(2)) << module->ToString();
  EXPECT_EQ(fusions[0].kind(), kFlyDslKind) << module->ToString();
  EXPECT_EQ(fusions[1].kind(), kFlyDslKind) << module->ToString();
  EXPECT_TRUE(RunAndCompareWithInterpreter(std::move(module)));
}

// A dot that contracts the first dimension of its left operand and the second
// of its right one, the other way round than a product written as A * B.
TEST_F(FlyDslExecutionTest, CompilesADotThatContractsOtherDimensions) {
  constexpr absl::string_view kHlo = R"(
HloModule other_dimensions

ENTRY main {
  lhs = f32[40,128] parameter(0)
  rhs = f32[192,40] parameter(1)
  ROOT product = f32[128,192] dot(lhs, rhs),
    lhs_contracting_dims={0}, rhs_contracting_dims={1}
})";
  HloModuleConfig config = ConfigWithFlyDsl();
  EnableOnly(config, {autotuner::Backend::FLYDSL});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       GetOptimizedModule(kHlo, config));
  EXPECT_THAT(FlyDslTilings(*module), IsOkAndHolds(SizeIs(1)))
      << module->ToString();
  EXPECT_TRUE(RunAndCompareWithInterpreter(std::move(module)));
}

}  // namespace
}  // namespace xla::gpu
