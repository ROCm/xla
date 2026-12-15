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

#include "xla/backends/gpu/core/autotuner/flydsl.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/casts.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "xla/backends/core/autotuner/backends.pb.h"
#include "xla/backends/core/autotuner/codegen_backend.h"
#include "xla/backends/core/mlir_context_pool.h"
#include "xla/backends/gpu/codegen/emitters/mlir_kernel_emitter.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/hlo/transforms/config_assigner_pass.h"
#include "xla/backends/gpu/runtime/custom_kernel_thunk.h"
#include "xla/backends/gpu/runtime/gpu_executable.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/compiler.h"
#include "xla/service/executable.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/platform_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::SizeIs;
using ::testing::UnorderedElementsAreArray;
using ::tsl::proto_testing::EqualsProto;

// A tiling as (tile_m, tile_n, tile_k).
using Tiling = std::tuple<int64_t, int64_t, int64_t>;

// The kernels that the lowering to Fly IR generates use one arrangement of
// matrix instructions, which takes this many threads.
constexpr int64_t kThreadsPerBlock = 256;

se::Platform* GetDefaultPlatform() {
  absl::StatusOr<se::Platform*> platform = PlatformUtil::GetDefaultPlatform();
  CHECK_OK(platform.status());
  return *platform;
}

std::unique_ptr<Compiler> GetCompilerForPlatform(se::Platform* platform) {
  absl::StatusOr<std::unique_ptr<Compiler>> compiler =
      Compiler::GetForPlatform(platform->id());
  CHECK_OK(compiler.status());
  return *std::move(compiler);
}

se::StreamExecutor* GetStreamExecutor(se::Platform* platform) {
  absl::StatusOr<se::StreamExecutor*> stream_executor =
      platform->ExecutorForDevice(0);
  CHECK_OK(stream_executor.status());
  return *stream_executor;
}

// C[m,n] = A[m,k] * B[k,n] as the fusion that GemmFusion makes of a dot,
// before any backend was chosen for it.
std::string GemmFusion(int64_t m, int64_t k, int64_t n,
                       absl::string_view type = "f32") {
  return absl::Substitute(R"(
gemm {
  p0 = $3[$0,$1] parameter(0)
  p1 = $3[$1,$2] parameter(1)
  ROOT dot = $3[$0,$2] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

ENTRY main {
  p0 = $3[$0,$1] parameter(0)
  p1 = $3[$1,$2] parameter(1)
  ROOT fusion = $3[$0,$2] fusion(p0, p1), kind=kCustom, calls=gemm,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})",
                          m, k, n, type);
}

// The product that the tests of the FlyDSL emitter compute. 192 is not a
// multiple of 128, so the last tile of 128 along N is one that the kernel
// moves back inside; 40 is not a multiple of 16 or 32, so with those tiles of
// K the kernel multiplies the 8 that are left after its loop.
std::string ReferenceGemmFusion() { return GemmFusion(128, 40, 192); }

class FlyDslBackendTest : public HloHardwareIndependentTestBase {
 protected:
  FlyDslBackendTest()
      : debug_options_(
            HloHardwareIndependentTestBase::GetDebugOptionsForTest()),
        platform_(GetDefaultPlatform()),
        stream_executor_(GetStreamExecutor(platform_)),
        target_config_(stream_executor_),
        compiler_(GetCompilerForPlatform(platform_)),
        backend_(&debug_options_, compiler_.get(), &target_config_,
                 &mlir_context_pool_) {}

  // The kernels that the backend offers for the root instruction of `hlo`.
  absl::StatusOr<std::vector<FlyDslGemmConfig>> GetKernels(
      absl::string_view hlo) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo));
    ABSL_ASSIGN_OR_RETURN(
        std::vector<std::unique_ptr<BackendConfig>> configs,
        backend_.GetSupportedConfigs(
            *module->entry_computation()->root_instruction()));
    std::vector<FlyDslGemmConfig> kernels;
    for (const std::unique_ptr<BackendConfig>& config : configs) {
      if (!config->has_flydsl_gemm()) {
        return absl::InternalError(absl::StrCat(
            "Not a config of the FlyDSL backend: ", config->DebugString()));
      }
      kernels.push_back(config->flydsl_gemm());
    }
    return kernels;
  }

  // The tilings of those kernels, each once, in the order in which the
  // backend offers them. A tiling is offered once per load path that it can
  // take.
  absl::StatusOr<std::vector<Tiling>> GetTilings(absl::string_view hlo) {
    ABSL_ASSIGN_OR_RETURN(std::vector<FlyDslGemmConfig> kernels,
                          GetKernels(hlo));
    std::vector<Tiling> tilings;
    for (const FlyDslGemmConfig& kernel : kernels) {
      const Tiling tiling = {kernel.tile_m(), kernel.tile_n(), kernel.tile_k()};
      if (std::find(tilings.begin(), tilings.end(), tiling) == tilings.end()) {
        tilings.push_back(tiling);
      }
    }
    return tilings;
  }

  // The same, as if the device were `device` and not the local GPU.
  absl::StatusOr<std::vector<Tiling>> GetTilingsOn(
      absl::string_view hlo, const se::DeviceDescription& device) {
    const se::DeviceDescription local_device =
        target_config_.device_description;
    target_config_.device_description = device;
    absl::StatusOr<std::vector<Tiling>> tilings = GetTilings(hlo);
    target_config_.device_description = local_device;
    return tilings;
  }

  static BackendConfig Config(int64_t tile_m, int64_t tile_n, int64_t tile_k,
                              FlyDslGemmConfig::LoadPath load_path =
                                  FlyDslGemmConfig::LOAD_PATH_DIRECT) {
    BackendConfig config;
    config.mutable_flydsl_gemm()->set_tile_m(tile_m);
    config.mutable_flydsl_gemm()->set_tile_n(tile_n);
    config.mutable_flydsl_gemm()->set_tile_k(tile_k);
    config.mutable_flydsl_gemm()->set_load_path(load_path);
    return config;
  }

  DebugOptions debug_options_;
  se::Platform* platform_;
  se::StreamExecutor* stream_executor_;
  Compiler::GpuTargetConfig target_config_;
  std::unique_ptr<Compiler> compiler_;
  MlirContextPool mlir_context_pool_{CreateMlirContext};
  FlyDslBackend backend_;
};

TEST_F(FlyDslBackendTest, IsTheFlyDslBackend) {
  EXPECT_EQ(backend_.backend(), autotuner::Backend::FLYDSL);
  EXPECT_EQ(backend_.name(), "FLYDSL");
  // New kernels are checked against a reference and are never the reference.
  EXPECT_TRUE(backend_.CanProduceWrongResults());
}

// A compilation only gets the backend if its flag is set, whether the list of
// backends is the default one, which names every backend, or was left empty,
// which means the same.
TEST_F(FlyDslBackendTest, IsEnabledOnlyByItsFlag) {
  const se::GpuComputeCapability& gpu_version =
      target_config_.device_description.gpu_compute_capability();
  DebugOptions debug_options = debug_options_;
  // The flag is off unless it is set.
  ASSERT_FALSE(debug_options.xla_gpu_experimental_enable_flydsl());
  ASSERT_THAT(debug_options.xla_config_assigner_backends(),
              Contains(autotuner::Backend::FLYDSL));

  for (bool empty_list : {false, true}) {
    SCOPED_TRACE(empty_list ? "empty list" : "default list");
    if (empty_list) {
      debug_options.clear_xla_config_assigner_backends();
    }
    debug_options.set_xla_gpu_experimental_enable_flydsl(false);
    EXPECT_THAT(GetEnabledBackendTypes(debug_options, gpu_version),
                Not(Contains(autotuner::Backend::FLYDSL)));
    debug_options.set_xla_gpu_experimental_enable_flydsl(true);
    EXPECT_THAT(GetEnabledBackendTypes(debug_options, gpu_version),
                Contains(autotuner::Backend::FLYDSL));
  }
}

// M = 128 and N = 192 take tiles of 32, 64 and 128, and K = 40 takes 4, 8, 16
// and 32: a tile has to be no larger than the matrix, and need not divide it.
TEST_F(FlyDslBackendTest, OffersTheTilingsThatFitTheMatrices) {
  std::vector<Tiling> expected;
  for (int64_t tile_m : {32, 64, 128}) {
    for (int64_t tile_n : {32, 64, 128}) {
      for (int64_t tile_k : {4, 8, 16, 32}) {
        expected.push_back({tile_m, tile_n, tile_k});
      }
    }
  }
  EXPECT_THAT(GetTilings(ReferenceGemmFusion()),
              IsOkAndHolds(UnorderedElementsAreArray(expected)));
}

TEST_F(FlyDslBackendTest, OffersNoTileLargerThanItsLimits) {
  ASSERT_OK_AND_ASSIGN(std::vector<Tiling> tilings,
                       GetTilings(GemmFusion(1024, 1024, 1024)));
  // Four sizes for M, four for N and five for K.
  EXPECT_EQ(tilings.size(), 80);
  for (const auto& [tile_m, tile_n, tile_k] : tilings) {
    EXPECT_LE(tile_m, 256);
    EXPECT_LE(tile_n, 256);
    EXPECT_LE(tile_k, 64);
  }
}

// 1056x1056 on the 256 compute units of an MI355X: of the tiles of powers of
// two whose blocks are no more than the compute units, the smallest are
// 64x128, 128x64 and 32x256, 256x32, of 153 and 165 blocks. Tiles of 160x32
// and 32x160 take 231 blocks and are smaller, so they are offered as well.
// 1024x1024 takes exactly 256 blocks of 32x128, and gets no tile more.
TEST_F(FlyDslBackendTest, OffersTheTilesThatFitTheComputeUnitsMoreClosely) {
  const se::DeviceDescription mi350 = TestGpuDeviceInfo::AMDMI350DeviceInfo();
  ASSERT_EQ(mi350.core_count(), 256);

  std::vector<Tiling> expected;
  for (int64_t tile_m : {32, 64, 128, 256}) {
    for (int64_t tile_n : {32, 64, 128, 256}) {
      for (int64_t tile_k : {4, 8, 16, 32, 64}) {
        expected.push_back({tile_m, tile_n, tile_k});
      }
    }
  }
  for (int64_t tile_k : {4, 8, 16, 32, 64}) {
    expected.push_back({32, 160, tile_k});
  }
  for (int64_t tile_k : {4, 8, 16, 32, 64}) {
    expected.push_back({160, 32, tile_k});
  }
  EXPECT_THAT(GetTilingsOn(GemmFusion(1056, 1056, 1056), mi350),
              IsOkAndHolds(ElementsAreArray(expected)));

  ASSERT_OK_AND_ASSIGN(std::vector<Tiling> tilings,
                       GetTilingsOn(GemmFusion(1024, 1024, 1024), mi350));
  EXPECT_EQ(tilings.size(), 80);
  for (const auto& [tile_m, tile_n, tile_k] : tilings) {
    EXPECT_TRUE(tile_m == 32 || tile_m == 64 || tile_m == 128 || tile_m == 256)
        << tile_m;
    EXPECT_TRUE(tile_n == 32 || tile_n == 64 || tile_n == 128 || tile_n == 256)
        << tile_n;
  }

  // A device that does not say how many compute units it has gets the tiles
  // of powers of two.
  se::DeviceDescription unknown = mi350;
  unknown.set_core_count(0);
  EXPECT_THAT(GetTilingsOn(GemmFusion(1056, 1056, 1056), unknown),
              IsOkAndHolds(SizeIs(80)));
}

// Every tiling is offered with the direct load path. Staging A through shared
// memory takes at least 16 of K per iteration, so the tilings with that much
// are offered with the two load paths through shared memory as well.
TEST_F(FlyDslBackendTest, OffersTheLoadPathsThatATilingCanTake) {
  ASSERT_OK_AND_ASSIGN(std::vector<FlyDslGemmConfig> kernels,
                       GetKernels(GemmFusion(1024, 1024, 1024)));
  std::map<Tiling, std::vector<FlyDslGemmConfig::LoadPath>> load_paths;
  for (const FlyDslGemmConfig& kernel : kernels) {
    load_paths[{kernel.tile_m(), kernel.tile_n(), kernel.tile_k()}].push_back(
        kernel.load_path());
  }
  EXPECT_EQ(load_paths.size(), 80);
  // 32 tilings take 4 or 8 of K, 48 take 16, 32 or 64.
  EXPECT_EQ(kernels.size(), 32 + 3 * 48);
  for (const auto& [tiling, offered] : load_paths) {
    const int64_t tile_k = std::get<2>(tiling);
    SCOPED_TRACE(absl::StrCat(std::get<0>(tiling), "x", std::get<1>(tiling),
                              "x", tile_k));
    if (tile_k >= 16) {
      EXPECT_THAT(
          offered,
          ElementsAre(FlyDslGemmConfig::LOAD_PATH_DIRECT,
                      FlyDslGemmConfig::LOAD_PATH_SHARED_MEMORY,
                      FlyDslGemmConfig::LOAD_PATH_SHARED_MEMORY_INTERLEAVED));
    } else {
      EXPECT_THAT(offered, ElementsAre(FlyDslGemmConfig::LOAD_PATH_DIRECT));
    }
  }
}

// The smallest product that has a tiling at all: one tile, one iteration.
TEST_F(FlyDslBackendTest, OffersTheOneTilingOfTheSmallestProduct) {
  EXPECT_THAT(GetTilings(GemmFusion(32, 4, 32)),
              IsOkAndHolds(ElementsAre(Tiling{32, 32, 4})));
}

// 100 is not a multiple of 32: the last tile along M and along N sticks out,
// and the kernel moves it back inside.
TEST_F(FlyDslBackendTest, OffersTilesThatDoNotDivideMAndN) {
  std::vector<Tiling> expected;
  for (int64_t tile_m : {32, 64}) {
    for (int64_t tile_n : {32, 64}) {
      for (int64_t tile_k : {4, 8, 16, 32}) {
        expected.push_back({tile_m, tile_n, tile_k});
      }
    }
  }
  EXPECT_THAT(GetTilings(GemmFusion(100, 40, 100)),
              IsOkAndHolds(UnorderedElementsAreArray(expected)));
}

// A contracted dimension of any size is offered the same tiles of K as one
// that they divide: the kernel multiplies what is left after its loop.
TEST_F(FlyDslBackendTest, OffersTilesThatDoNotDivideK) {
  // 1028 is 4 * 257, 1000 is 8 * 125, and 1001 is no multiple of 4 at all.
  ASSERT_OK_AND_ASSIGN(std::vector<Tiling> tilings_of_1024,
                       GetTilings(GemmFusion(1024, 1024, 1024)));
  for (int64_t k : {1028, 1000, 1001}) {
    SCOPED_TRACE(absl::StrCat("k=", k));
    EXPECT_THAT(GetTilings(GemmFusion(1024, k, 1024)),
                IsOkAndHolds(UnorderedElementsAreArray(tilings_of_1024)));
  }
  // 42 is no multiple of 4, which a matrix instruction takes of K: the last
  // one gets the 2 that are there.
  std::vector<Tiling> expected;
  for (int64_t tile_m : {32, 64, 128}) {
    for (int64_t tile_n : {32, 64, 128}) {
      for (int64_t tile_k : {4, 8, 16, 32}) {
        expected.push_back({tile_m, tile_n, tile_k});
      }
    }
  }
  EXPECT_THAT(GetTilings(GemmFusion(128, 42, 192)),
              IsOkAndHolds(UnorderedElementsAreArray(expected)));
  // Less of K than one matrix instruction takes: one tile, of which a part
  // exists.
  EXPECT_THAT(GetTilings(GemmFusion(32, 3, 32)),
              IsOkAndHolds(ElementsAre(Tiling{32, 32, 4})));
}

// A tile of the output cannot be larger than the output.
TEST_F(FlyDslBackendTest, OffersNothingIfNoTileFitsTheOutput) {
  EXPECT_THAT(GetTilings(GemmFusion(16, 40, 192)), IsOkAndHolds(IsEmpty()));
  EXPECT_THAT(GetTilings(GemmFusion(128, 40, 16)), IsOkAndHolds(IsEmpty()));
}

TEST_F(FlyDslBackendTest, OffersNothingForOtherTypesThanF32) {
  for (absl::string_view type : {"bf16", "f16", "f64", "s32"}) {
    SCOPED_TRACE(type);
    EXPECT_THAT(GetTilings(GemmFusion(128, 40, 192, type)),
                IsOkAndHolds(IsEmpty()));
  }
}

// The contracted dimension may be either one of each matrix.
TEST_F(FlyDslBackendTest, OffersTilingsWhateverSideIsContracted) {
  constexpr absl::string_view kHlo = R"(
gemm {
  p0 = f32[40,128] parameter(0)
  p1 = f32[192,40] parameter(1)
  ROOT dot = f32[128,192] dot(p0, p1),
    lhs_contracting_dims={0}, rhs_contracting_dims={1}
}

ENTRY main {
  p0 = f32[40,128] parameter(0)
  p1 = f32[192,40] parameter(1)
  ROOT fusion = f32[128,192] fusion(p0, p1), kind=kCustom, calls=gemm,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})";
  ASSERT_OK_AND_ASSIGN(std::vector<Tiling> tilings, GetTilings(kHlo));
  ASSERT_OK_AND_ASSIGN(std::vector<Tiling> reference_tilings,
                       GetTilings(ReferenceGemmFusion()));
  EXPECT_THAT(tilings, Not(IsEmpty()));
  EXPECT_THAT(tilings, UnorderedElementsAreArray(reference_tilings));
}

// A fusion that computes its result from the product element by element, with
// constants, gets the kernels of the product: the operations change nothing
// about how the kernel multiplies.
TEST_F(FlyDslBackendTest, OffersTheKernelsOfTheProductForOperationsOnIt) {
  ASSERT_OK_AND_ASSIGN(const std::vector<FlyDslGemmConfig> of_the_product,
                       GetKernels(ReferenceGemmFusion()));
  ASSERT_THAT(of_the_product, Not(IsEmpty()));
  std::vector<std::string> expected;
  for (const FlyDslGemmConfig& kernel : of_the_product) {
    expected.push_back(kernel.ShortDebugString());
  }

  // max(0, 3 * -dot), where dot is the product of 2 * A and B.
  ASSERT_OK_AND_ASSIGN(const std::vector<FlyDslGemmConfig> kernels,
                       GetKernels(R"(
gemm {
  p0 = f32[128,40] parameter(0)
  p1 = f32[40,192] parameter(1)
  two = f32[] constant(2)
  twos = f32[128,40] broadcast(two), dimensions={}
  doubled = f32[128,40] multiply(p0, twos)
  dot = f32[128,192] dot(doubled, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  negated = f32[128,192] negate(dot)
  three = f32[] constant(3)
  threes = f32[128,192] broadcast(three), dimensions={}
  scaled = f32[128,192] multiply(negated, threes)
  zero = f32[] constant(0)
  zeros = f32[128,192] broadcast(zero), dimensions={}
  ROOT relu = f32[128,192] maximum(scaled, zeros)
}

ENTRY main {
  p0 = f32[128,40] parameter(0)
  p1 = f32[40,192] parameter(1)
  ROOT fusion = f32[128,192] fusion(p0, p1), kind=kCustom, calls=gemm,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})"));
  std::vector<std::string> offered;
  for (const FlyDslGemmConfig& kernel : kernels) {
    offered.push_back(kernel.ShortDebugString());
  }
  EXPECT_THAT(offered, ElementsAreArray(expected));
}

// What the lowering does not take is not offered, although the sizes of
// these products would tile.
TEST_F(FlyDslBackendTest, OffersNothingForWhatTheLoweringDoesNotTake) {
  // An operation on the result that is not plain arithmetic.
  EXPECT_THAT(GetTilings(R"(
gemm {
  p0 = f32[128,40] parameter(0)
  p1 = f32[40,192] parameter(1)
  dot = f32[128,192] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  ROOT exp = f32[128,192] exponential(dot)
}

ENTRY main {
  p0 = f32[128,40] parameter(0)
  p1 = f32[40,192] parameter(1)
  ROOT fusion = f32[128,192] fusion(p0, p1), kind=kCustom, calls=gemm,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})"),
              IsOkAndHolds(IsEmpty()));

  // A result of another shape than the product.
  EXPECT_THAT(GetTilings(R"(
gemm {
  p0 = f32[128,40] parameter(0)
  p1 = f32[40,192] parameter(1)
  dot = f32[128,192] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  ROOT transposed = f32[192,128] transpose(dot), dimensions={1,0}
}

ENTRY main {
  p0 = f32[128,40] parameter(0)
  p1 = f32[40,192] parameter(1)
  ROOT fusion = f32[192,128] fusion(p0, p1), kind=kCustom, calls=gemm,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})"),
              IsOkAndHolds(IsEmpty()));

  // An operation on an operand of the dot that is not plain arithmetic.
  EXPECT_THAT(GetTilings(R"(
gemm {
  p0 = f32[128,40] parameter(0)
  p1 = f32[40,192] parameter(1)
  exp = f32[128,40] exponential(p0)
  ROOT dot = f32[128,192] dot(exp, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

ENTRY main {
  p0 = f32[128,40] parameter(0)
  p1 = f32[40,192] parameter(1)
  ROOT fusion = f32[128,192] fusion(p0, p1), kind=kCustom, calls=gemm,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})"),
              IsOkAndHolds(IsEmpty()));

  // A batch of products.
  EXPECT_THAT(GetTilings(R"(
gemm {
  p0 = f32[2,128,40] parameter(0)
  p1 = f32[2,40,192] parameter(1)
  ROOT dot = f32[2,128,192] dot(p0, p1),
    lhs_batch_dims={0}, rhs_batch_dims={0},
    lhs_contracting_dims={2}, rhs_contracting_dims={1}
}

ENTRY main {
  p0 = f32[2,128,40] parameter(0)
  p1 = f32[2,40,192] parameter(1)
  ROOT fusion = f32[2,128,192] fusion(p0, p1), kind=kCustom, calls=gemm,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})"),
              IsOkAndHolds(IsEmpty()));

  // A matrix times a vector.
  EXPECT_THAT(GetTilings(R"(
gemm {
  p0 = f32[128,40] parameter(0)
  p1 = f32[40] parameter(1)
  ROOT dot = f32[128] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

ENTRY main {
  p0 = f32[128,40] parameter(0)
  p1 = f32[40] parameter(1)
  ROOT fusion = f32[128] fusion(p0, p1), kind=kCustom, calls=gemm,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})"),
              IsOkAndHolds(IsEmpty()));
}

// Only the fusions that GemmFusion makes are taken. The other kinds belong to
// other backends, and a FlyDSL fusion already has its tiling.
TEST_F(FlyDslBackendTest, OffersNothingForOtherInstructions) {
  for (absl::string_view kind :
       {"__triton", "__triton_nested_gemm_fusion", "__flydsl", "__cudnn$fusion",
        "__custom_fusion"}) {
    SCOPED_TRACE(kind);
    EXPECT_THAT(GetTilings(absl::Substitute(R"(
gemm {
  p0 = f32[128,40] parameter(0)
  p1 = f32[40,192] parameter(1)
  ROOT dot = f32[128,192] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

ENTRY main {
  p0 = f32[128,40] parameter(0)
  p1 = f32[40,192] parameter(1)
  ROOT fusion = f32[128,192] fusion(p0, p1), kind=kCustom, calls=gemm,
    backend_config={"fusion_backend_config":{"kind":"$0"}}
})",
                                            kind)),
                IsOkAndHolds(IsEmpty()));
  }

  // A fusion without a backend config.
  EXPECT_THAT(GetTilings(R"(
gemm {
  p0 = f32[128,40] parameter(0)
  p1 = f32[40,192] parameter(1)
  ROOT dot = f32[128,192] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

ENTRY main {
  p0 = f32[128,40] parameter(0)
  p1 = f32[40,192] parameter(1)
  ROOT fusion = f32[128,192] fusion(p0, p1), kind=kLoop, calls=gemm
})"),
              IsOkAndHolds(IsEmpty()));

  // A dot that is not in a fusion.
  EXPECT_THAT(GetTilings(R"(
ENTRY main {
  p0 = f32[128,40] parameter(0)
  p1 = f32[40,192] parameter(1)
  ROOT dot = f32[128,192] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"),
              IsOkAndHolds(IsEmpty()));
}

// The answer follows the device that is compiled for, which need not be the
// local one: the MI300 and MI350 series have the matrix instruction that the
// lowering uses, the others have no rule and get nothing.
TEST_F(FlyDslBackendTest, OffersTilingsOnTheChipsTheLoweringHasARuleFor) {
  const std::string hlo = ReferenceGemmFusion();
  ASSERT_OK_AND_ASSIGN(std::vector<Tiling> local_tilings, GetTilings(hlo));
  ASSERT_THAT(local_tilings, Not(IsEmpty()));

  EXPECT_THAT(GetTilingsOn(hlo, TestGpuDeviceInfo::AMDMI300DeviceInfo()),
              IsOkAndHolds(UnorderedElementsAreArray(local_tilings)));
  EXPECT_THAT(GetTilingsOn(hlo, TestGpuDeviceInfo::AMDMI350DeviceInfo()),
              IsOkAndHolds(UnorderedElementsAreArray(local_tilings)));

  EXPECT_THAT(GetTilingsOn(hlo, TestGpuDeviceInfo::AMDMI210DeviceInfo()),
              IsOkAndHolds(IsEmpty()));
  EXPECT_THAT(GetTilingsOn(hlo, TestGpuDeviceInfo::AMDRX7900DeviceInfo()),
              IsOkAndHolds(IsEmpty()));
  EXPECT_THAT(GetTilingsOn(hlo, TestGpuDeviceInfo::H100SXMDeviceInfo()),
              IsOkAndHolds(IsEmpty()));
}

TEST_F(FlyDslBackendTest, HasNoDefaultConfig) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(ReferenceGemmFusion()));
  // Nothing says which tiling is a good one without timing it.
  EXPECT_THAT(backend_.GetDefaultConfig(
                  *module->entry_computation()->root_instruction()),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST_F(FlyDslBackendTest, ApplyConfigMakesAFlyDslFusionWithTheTiling) {
  // The fusion says how Triton should compile it, which must not survive.
  constexpr absl::string_view kHlo = R"(
gemm {
  p0 = f32[128,40] parameter(0)
  p1 = f32[40,192] parameter(1)
  ROOT dot = f32[128,192] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

ENTRY main {
  p0 = f32[128,40] parameter(0)
  p1 = f32[40,192] parameter(1)
  ROOT fusion = f32[128,192] fusion(p0, p1), kind=kCustom, calls=gemm,
    backend_config={"fusion_backend_config":{
      "kind":"__triton_gemm",
      "triton_gemm_config":{
        "block_m":"16","block_n":"16","block_k":"16",
        "split_k":"1","num_stages":"1","num_warps":"4","num_ctas":"1"}}}
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* fusion = module->entry_computation()->root_instruction();

  // Three different sizes, so that none can be taken for another.
  ASSERT_THAT(backend_.ApplyConfig(*fusion, Config(64, 32, 8)), IsOk());

  EXPECT_EQ(fusion->opcode(), HloOpcode::kFusion);
  EXPECT_EQ(fusion->fusion_kind(), HloInstruction::FusionKind::kCustom);
  ASSERT_OK_AND_ASSIGN(GpuBackendConfig gpu_config,
                       fusion->backend_config<GpuBackendConfig>());
  EXPECT_THAT(gpu_config.fusion_backend_config(), EqualsProto(R"pb(
                kind: "__flydsl"
                block_level_fusion_config {
                  output_tiles { sizes: 64 sizes: 32 }
                  sequential_tile_sizes: 8
                }
                flydsl_gemm_config { tile_m: 64 tile_n: 32 tile_k: 8 }
              )pb"));
  // The tiling is all in the config of the fusion; the dot is as it was.
  EXPECT_FALSE(fusion->fused_expression_root()->has_backend_config());
  EXPECT_EQ(fusion->fused_instructions_computation()->instruction_count(), 3);
}

// The load path is not part of a tiling, so the fusion keeps the whole config.
TEST_F(FlyDslBackendTest, ApplyConfigKeepsTheLoadPath) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(GemmFusion(128, 64, 192)));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  ASSERT_THAT(
      backend_.ApplyConfig(
          *fusion,
          Config(64, 32, 16,
                 FlyDslGemmConfig::LOAD_PATH_SHARED_MEMORY_INTERLEAVED)),
      IsOk());
  ASSERT_OK_AND_ASSIGN(GpuBackendConfig gpu_config,
                       fusion->backend_config<GpuBackendConfig>());
  EXPECT_THAT(gpu_config.fusion_backend_config(), EqualsProto(R"pb(
                kind: "__flydsl"
                block_level_fusion_config {
                  output_tiles { sizes: 64 sizes: 32 }
                  sequential_tile_sizes: 16
                }
                flydsl_gemm_config {
                  tile_m: 64
                  tile_n: 32
                  tile_k: 16
                  load_path: LOAD_PATH_SHARED_MEMORY_INTERLEAVED
                }
              )pb"));
}

TEST_F(FlyDslBackendTest, ApplyConfigRefusesWhatFlyDslCannotCompile) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(ReferenceGemmFusion()));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  const std::string fusion_before = fusion->ToString();

  // A config of another backend.
  BackendConfig triton_config;
  triton_config.mutable_triton()->set_block_m(64);
  EXPECT_THAT(backend_.ApplyConfig(*fusion, triton_config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected FlyDslGemmConfig")));
  EXPECT_THAT(backend_.ApplyConfig(*fusion, BackendConfig()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected FlyDslGemmConfig")));

  // Tilings that the lowering does not take. A config can come from a cache
  // or from a flag, so it is not always one that this backend offered.
  struct BadTiling {
    absl::string_view what;
    BackendConfig config;
  };
  const BadTiling bad_tilings[] = {
      {"a tile of N that is larger than C", Config(64, 256, 8)},
      {"a tile of M that is no multiple of 32", Config(16, 64, 8)},
      {"a tile of K that is no multiple of 4", Config(64, 64, 2)},
      {"no tile of M", Config(0, 64, 8)},
      {"a negative tile of K", Config(64, 64, -8)},
      {"shared memory with too little of K per iteration to stage A",
       Config(64, 64, 8, FlyDslGemmConfig::LOAD_PATH_SHARED_MEMORY)},
  };
  for (const BadTiling& bad_tiling : bad_tilings) {
    SCOPED_TRACE(bad_tiling.what);
    EXPECT_THAT(backend_.ApplyConfig(*fusion, bad_tiling.config),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         AllOf(HasSubstr("FlyDslBackend cannot apply"),
                               HasSubstr("fusion"))));
  }

  // A refused config leaves the fusion alone.
  EXPECT_EQ(fusion->ToString(), fusion_before);

  // An instruction that is no GEMM fusion.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> dot_module,
                       ParseAndReturnVerifiedModule(R"(
ENTRY main {
  p0 = f32[128,40] parameter(0)
  p1 = f32[40,192] parameter(1)
  ROOT dot = f32[128,192] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));
  EXPECT_THAT(
      backend_.ApplyConfig(*dot_module->entry_computation()->root_instruction(),
                           Config(64, 64, 8)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("does not support this instruction")));
}

// Every config that is offered compiles to one kernel that FlyDSL generated,
// launched with one block per tile of the output. The product is small, and
// still has 60 tilings: four tiles of M, three of N and five of K. The 36
// tilings that take 16 of K or more come with three load paths.
TEST_F(FlyDslBackendTest, CompilesEveryConfigItOffers) {
  constexpr int64_t kM = 256;
  constexpr int64_t kK = 64;
  constexpr int64_t kN = 128;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(GemmFusion(kM, kK, kN)));
  const HloInstruction& fusion =
      *module->entry_computation()->root_instruction();
  const std::string fusion_before = fusion.ToString();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       backend_.GetSupportedConfigs(fusion));
  ASSERT_EQ(configs.size(), 24 + 3 * 36);

  for (const std::unique_ptr<BackendConfig>& config : configs) {
    const FlyDslGemmConfig& tiling = config->flydsl_gemm();
    const std::string tiling_name = absl::StrCat(
        tiling.tile_m(), "x", tiling.tile_n(), "x", tiling.tile_k(), " ",
        FlyDslGemmConfig::LoadPath_Name(tiling.load_path()));
    SCOPED_TRACE(tiling_name);
    const absl::Time start = absl::Now();
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<Executable> executable,
                         backend_.Compile(fusion, *config));
    LOG(INFO) << "Compiled the tiling " << tiling_name << " in "
              << absl::Now() - start;

    const ThunkSequence& thunks =
        absl::down_cast<GpuExecutable*>(executable.get())
            ->thunk_executor()
            .thunks();
    ASSERT_EQ(thunks.size(), 1);
    const auto* kernel =
        dynamic_cast<const CustomKernelThunk*>(thunks.front().get());
    ASSERT_NE(kernel, nullptr) << thunks.front()->ToString(0);
    EXPECT_EQ(kernel->launch_dimensions(),
              LaunchDimensions((kM / tiling.tile_m()) * (kN / tiling.tile_n()),
                               kThreadsPerBlock));
  }

  // Compiling works on a copy.
  EXPECT_EQ(fusion.ToString(), fusion_before);
}

}  // namespace
}  // namespace gpu
}  // namespace xla
