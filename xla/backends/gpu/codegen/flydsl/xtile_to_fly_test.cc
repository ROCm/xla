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

// Takes XTile modules as XLA emits them for a matrix product, lowers them to
// Fly IR, compiles that with FlyDSL and runs the kernel on the GPU. The
// modules are what `fusion_to_triton --xla_dump_to=<dir>
// --xla_dump_emitter_re=triton-fusion` writes before any Triton pass runs.

#include "xla/backends/gpu/codegen/flydsl/xtile_to_fly.h"

#include <iterator>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "xla/backends/gpu/codegen/flydsl/fly_ir_compiler.h"
#include "xla/backends/gpu/codegen/flydsl/fly_ir_test_base.h"
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/kernel.h"
#include "xla/stream_executor/kernel_args.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/stream.h"

namespace xla::gpu {
namespace {

namespace se = ::stream_executor;

using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

// C[m, n] = init + A * B over a dimension of size k, and the XTile module
// that computes it.
struct MatmulCase {
  std::string name;
  std::string xtile;
  int m;
  int n;
  int k;
  // The lhs buffer is row-major [m, k], or [k, m] if this is set.
  bool lhs_k_first;
  // The rhs buffer is row-major [k, n], or [n, k] if this is set.
  bool rhs_n_first;
  // What the accumulator starts at.
  float init;
  // One block per tile of C.
  int blocks;
};

std::ostream& operator<<(std::ostream& os, const MatmulCase& matmul) {
  return os << matmul.name;
}

// C[128,192] = A[128,40] * B[40,192] in 64x64 tiles, 8 of the contracted
// dimension per iteration.
constexpr char kMatmul[] = R"(
#indexing_map = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid mod 2) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 4]">
#indexing_map1 = #xla.indexing_map<"(pid, tid)[k_0] -> (k_0 * 8), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 4]">
#indexing_map2 = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid / 2) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 4]">
#indexing_map3 = #xla.indexing_map<"(pid, tid) -> ((pid mod 2) * 64), domain: pid in [0, 5], tid in [0, 0]">
#indexing_map4 = #xla.indexing_map<"(pid, tid) -> ((pid / 2) * 64), domain: pid in [0, 5], tid in [0, 0]">
module {
  xtile.entry_func @triton_fn(%arg0: memref<128x40xf32>, %arg1: memref<40x192xf32>, %arg2: memref<128x192xf32>, %arg3: index {xla.range = [0 : index, 5 : index]}) {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
    %c0 = arith.constant 0 : index
    %c5 = arith.constant 5 : index
    %c1 = arith.constant 1 : index
    %0 = scf.for %arg4 = %c0 to %c5 step %c1 iter_args(%arg5 = %cst) -> (tensor<64x64xf32>) {
      %3 = arith.index_cast %arg4 : index to i32
      %4 = xla.apply_indexing #indexing_map(%arg3, %arg3)[%arg4]
      %5 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %6 = xtile.extract %arg0[%4, %5] [64, 8] [1, 1] : memref<128x40xf32> -> tensor<64x8xf32>
      %7 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %8 = xla.apply_indexing #indexing_map2(%arg3, %arg3)[%arg4]
      %9 = xtile.extract %arg1[%7, %8] [8, 64] [1, 1] : memref<40x192xf32> -> tensor<8x64xf32>
      %cst_0 = arith.constant 0.000000e+00 : f32
      %cst_1 = arith.constant 0.000000e+00 : f32
      %10 = stablehlo.dot_general %6, %9, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = f32, rhs_precision_type = f32, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<64x8xf32>, tensor<8x64xf32>) -> tensor<64x64xf32>
      %11 = arith.addf %arg5, %10 : tensor<64x64xf32>
      scf.yield %11 : tensor<64x64xf32>
    }
    %1 = xla.apply_indexing #indexing_map3(%arg3, %arg3)
    %2 = xla.apply_indexing #indexing_map4(%arg3, %arg3)
    xtile.insert %0 into %arg2[%1, %2] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<128x192xf32>
    xtile.return
  }
}
)";

// C[128,192] = transpose(A[40,128]) * transpose(B[192,40]) in 32x64 tiles,
// 4 of the contracted dimension per iteration: the lhs contracts its
// dimension 0 and the rhs its dimension 1, and the tile is the smallest that
// the matrix instructions of a block cover along M and K.
constexpr char kTransposedMatmul[] = R"(
#indexing_map = #xla.indexing_map<"(pid, tid)[k_0] -> (k_0 * 4), domain: pid in [0, 11], tid in [0, 0], k_0 in [0, 9]">
#indexing_map1 = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid mod 4) * 32), domain: pid in [0, 11], tid in [0, 0], k_0 in [0, 9]">
#indexing_map2 = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid / 4) * 64), domain: pid in [0, 11], tid in [0, 0], k_0 in [0, 9]">
#indexing_map3 = #xla.indexing_map<"(pid, tid) -> ((pid mod 4) * 32), domain: pid in [0, 11], tid in [0, 0]">
#indexing_map4 = #xla.indexing_map<"(pid, tid) -> ((pid / 4) * 64), domain: pid in [0, 11], tid in [0, 0]">
module {
  xtile.entry_func @triton_fn(%arg0: memref<40x128xf32>, %arg1: memref<192x40xf32>, %arg2: memref<128x192xf32>, %arg3: index {xla.range = [0 : index, 11 : index]}) {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x64xf32>
    %c0 = arith.constant 0 : index
    %c10 = arith.constant 10 : index
    %c1 = arith.constant 1 : index
    %0 = scf.for %arg4 = %c0 to %c10 step %c1 iter_args(%arg5 = %cst) -> (tensor<32x64xf32>) {
      %3 = arith.index_cast %arg4 : index to i32
      %4 = xla.apply_indexing #indexing_map(%arg3, %arg3)[%arg4]
      %5 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %6 = xtile.extract %arg0[%4, %5] [4, 32] [1, 1] : memref<40x128xf32> -> tensor<4x32xf32>
      %7 = xla.apply_indexing #indexing_map2(%arg3, %arg3)[%arg4]
      %8 = xla.apply_indexing #indexing_map(%arg3, %arg3)[%arg4]
      %9 = xtile.extract %arg1[%7, %8] [64, 4] [1, 1] : memref<192x40xf32> -> tensor<64x4xf32>
      %cst_0 = arith.constant 0.000000e+00 : f32
      %cst_1 = arith.constant 0.000000e+00 : f32
      %10 = stablehlo.dot_general %6, %9, contracting_dims = [0] x [1], precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = f32, rhs_precision_type = f32, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<4x32xf32>, tensor<64x4xf32>) -> tensor<32x64xf32>
      %11 = arith.addf %arg5, %10 : tensor<32x64xf32>
      scf.yield %11 : tensor<32x64xf32>
    }
    %1 = xla.apply_indexing #indexing_map3(%arg3, %arg3)
    %2 = xla.apply_indexing #indexing_map4(%arg3, %arg3)
    xtile.insert %0 into %arg2[%1, %2] [32, 64] [1, 1] : tensor<32x64xf32> -> memref<128x192xf32>
    xtile.return
  }
}
)";

// kMatmul changed by hand in what the lowering accepts and XLA does not emit:
// the accumulator starts at 1 and is the second operand of the sum, and the
// product names no dot algorithm.
constexpr char kMatmulFromOne[] = R"(
#indexing_map = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid mod 2) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 4]">
#indexing_map1 = #xla.indexing_map<"(pid, tid)[k_0] -> (k_0 * 8), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 4]">
#indexing_map2 = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid / 2) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 4]">
#indexing_map3 = #xla.indexing_map<"(pid, tid) -> ((pid mod 2) * 64), domain: pid in [0, 5], tid in [0, 0]">
#indexing_map4 = #xla.indexing_map<"(pid, tid) -> ((pid / 2) * 64), domain: pid in [0, 5], tid in [0, 0]">
module {
  xtile.entry_func @triton_fn(%arg0: memref<128x40xf32>, %arg1: memref<40x192xf32>, %arg2: memref<128x192xf32>, %arg3: index {xla.range = [0 : index, 5 : index]}) {
    %cst = arith.constant dense<1.000000e+00> : tensor<64x64xf32>
    %c0 = arith.constant 0 : index
    %c5 = arith.constant 5 : index
    %c1 = arith.constant 1 : index
    %0 = scf.for %arg4 = %c0 to %c5 step %c1 iter_args(%arg5 = %cst) -> (tensor<64x64xf32>) {
      %4 = xla.apply_indexing #indexing_map(%arg3, %arg3)[%arg4]
      %5 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %6 = xtile.extract %arg0[%4, %5] [64, 8] [1, 1] : memref<128x40xf32> -> tensor<64x8xf32>
      %7 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %8 = xla.apply_indexing #indexing_map2(%arg3, %arg3)[%arg4]
      %9 = xtile.extract %arg1[%7, %8] [8, 64] [1, 1] : memref<40x192xf32> -> tensor<8x64xf32>
      %10 = stablehlo.dot_general %6, %9, contracting_dims = [1] x [0] : (tensor<64x8xf32>, tensor<8x64xf32>) -> tensor<64x64xf32>
      %11 = arith.addf %10, %arg5 : tensor<64x64xf32>
      scf.yield %11 : tensor<64x64xf32>
    }
    %1 = xla.apply_indexing #indexing_map3(%arg3, %arg3)
    %2 = xla.apply_indexing #indexing_map4(%arg3, %arg3)
    xtile.insert %0 into %arg2[%1, %2] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<128x192xf32>
    xtile.return
  }
}
)";

// The transposed product with a 32x96 output tile, which XLA pads to 32x128.
// 192 is not a multiple of 128, so the second tile along N reaches past the
// end of the rhs and of the output. The kernel moves that tile back to end
// where they end.
constexpr char kMatmulWithPartialTiles[] = R"(
#indexing_map = #xla.indexing_map<"(pid, tid)[k_0] -> (k_0 * 4), domain: pid in [0, 7], tid in [0, 0], k_0 in [0, 9]">
#indexing_map1 = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid mod 4) * 32), domain: pid in [0, 7], tid in [0, 0], k_0 in [0, 9]">
#indexing_map2 = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid / 4) * 128), domain: pid in [0, 7], tid in [0, 0], k_0 in [0, 9]">
#indexing_map3 = #xla.indexing_map<"(pid, tid) -> ((pid mod 4) * 32), domain: pid in [0, 7], tid in [0, 0]">
#indexing_map4 = #xla.indexing_map<"(pid, tid) -> ((pid / 4) * 128), domain: pid in [0, 7], tid in [0, 0]">
module {
  xtile.entry_func @triton_fn(%arg0: memref<40x128xf32>, %arg1: memref<192x40xf32>, %arg2: memref<128x192xf32>, %arg3: index {xla.range = [0 : index, 7 : index]}) {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x128xf32>
    %c0 = arith.constant 0 : index
    %c10 = arith.constant 10 : index
    %c1 = arith.constant 1 : index
    %0 = scf.for %arg4 = %c0 to %c10 step %c1 iter_args(%arg5 = %cst) -> (tensor<32x128xf32>) {
      %3 = arith.index_cast %arg4 : index to i32
      %4 = xla.apply_indexing #indexing_map(%arg3, %arg3)[%arg4]
      %5 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %6 = xtile.extract %arg0[%4, %5] [4, 32] [1, 1] : memref<40x128xf32> -> tensor<4x32xf32>
      %7 = xla.apply_indexing #indexing_map2(%arg3, %arg3)[%arg4]
      %8 = xla.apply_indexing #indexing_map(%arg3, %arg3)[%arg4]
      %9 = xtile.extract %arg1[%7, %8] [128, 4] [1, 1] : memref<192x40xf32> -> tensor<128x4xf32>
      %cst_0 = arith.constant 0.000000e+00 : f32
      %cst_1 = arith.constant 0.000000e+00 : f32
      %10 = stablehlo.dot_general %6, %9, contracting_dims = [0] x [1], precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = f32, rhs_precision_type = f32, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<4x32xf32>, tensor<128x4xf32>) -> tensor<32x128xf32>
      %11 = arith.addf %arg5, %10 : tensor<32x128xf32>
      scf.yield %11 : tensor<32x128xf32>
    }
    %1 = xla.apply_indexing #indexing_map3(%arg3, %arg3)
    %2 = xla.apply_indexing #indexing_map4(%arg3, %arg3)
    xtile.insert %0 into %arg2[%1, %2] [32, 128] [1, 1] : tensor<32x128xf32> -> memref<128x192xf32>
    xtile.return
  }
}
)";

class XTileToFlyTest : public FlyIrDeviceTest {
 protected:
  void SetUp() override {
    FlyIrDeviceTest::SetUp();
    mlir::DialectRegistry registry;
    RegisterXTileDialects(registry);
    context_.appendDialectRegistry(registry);
  }

  absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> Parse(
      absl::string_view text) {
    mlir::OwningOpRef<mlir::ModuleOp> module =
        mlir::parseSourceString<mlir::ModuleOp>(
            llvm::StringRef(text.data(), text.size()),
            mlir::ParserConfig(&context_));
    if (!module) {
      return absl::InvalidArgumentError("The XTile module does not parse");
    }
    return module;
  }

  // Lowers `matmul` to a kernel that loads its tiles as `load_path` says,
  // runs it on the device and expects the product that the host computes.
  void ExpectMatchesHostMatmul(const MatmulCase& matmul, FlyLoadPath load_path);
};

class XTileToFlyMatmulTest : public XTileToFlyTest,
                             public ::testing::WithParamInterface<MatmulCase> {
};

TEST_P(XTileToFlyMatmulTest, MatchesHostMatmulOnDevice) {
  if (!HasCdna3Mfma()) {
    GTEST_SKIP() << "The lowering has a matrix instruction rule for gfx942 "
                 << "and gfx950 only, not for " << rocm_cc_.gfx_version();
  }
  ExpectMatchesHostMatmul(GetParam(), FlyLoadPath::kDirect);
}

void XTileToFlyTest::ExpectMatchesHostMatmul(const MatmulCase& matmul,
                                             FlyLoadPath load_path) {
  ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                       Parse(matmul.xtile));
  ASSERT_OK_AND_ASSIGN(FlyKernelLaunch launch,
                       LowerXTileToFly(*module, rocm_cc_, load_path));
  EXPECT_EQ(launch.kernel_name, "triton_fn");
  ASSERT_EQ(launch.num_buffers, 3);
  EXPECT_EQ(launch.num_blocks, matmul.blocks);
  EXPECT_EQ(launch.threads_per_block, 256);

  ASSERT_OK_AND_ASSIGN(FlyDslBinary binary, CompileFlyIr(*module, rocm_cc_));
  EXPECT_THAT(binary.kernel_names, ElementsAre(launch.kernel_name));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<se::Kernel> kernel,
      LoadKernel(std::move(binary), launch.kernel_name, launch.num_buffers));

  // Small integers, so that the result is exact in f32. They differ along
  // every dimension, so that a swapped index or a tile in the wrong place
  // shows.
  auto a_at = [&](int m, int k) {
    return matmul.lhs_k_first ? k * matmul.m + m : m * matmul.k + k;
  };
  auto b_at = [&](int k, int n) {
    return matmul.rhs_n_first ? n * matmul.k + k : k * matmul.n + n;
  };
  std::vector<float> a_host(matmul.m * matmul.k), b_host(matmul.k * matmul.n),
      expected(matmul.m * matmul.n, matmul.init);
  for (int m = 0; m < matmul.m; ++m) {
    for (int k = 0; k < matmul.k; ++k) {
      a_host[a_at(m, k)] = static_cast<float>((3 * m + 5 * k) % 7 - 3);
    }
  }
  for (int k = 0; k < matmul.k; ++k) {
    for (int n = 0; n < matmul.n; ++n) {
      b_host[b_at(k, n)] = static_cast<float>((k + 3 * n) % 5 - 2);
    }
  }
  for (int m = 0; m < matmul.m; ++m) {
    for (int n = 0; n < matmul.n; ++n) {
      for (int k = 0; k < matmul.k; ++k) {
        expected[m * matmul.n + n] += a_host[a_at(m, k)] * b_host[b_at(k, n)];
      }
    }
  }

  DeviceArray<float> a(executor_, a_host.size()), b(executor_, b_host.size()),
      c(executor_, expected.size());
  ASSERT_OK(a.CopyFromHost(stream_.get(), a_host));
  ASSERT_OK(b.CopyFromHost(stream_.get(), b_host));
  ASSERT_OK(c.CopyFromHost(stream_.get(),
                           std::vector<float>(expected.size(), -1.0f)));

  std::vector<se::DeviceAddressBase> args = {a.address(), b.address(),
                                             c.address()};
  ASSERT_OK(kernel->Launch(se::ThreadDim(launch.threads_per_block),
                           se::BlockDim(launch.num_blocks),
                           /*cluster_dims=*/std::nullopt, stream_.get(),
                           *se::PackKernelArgs(args, /*shmem_bytes=*/0)));
  ASSERT_OK(stream_->BlockHostUntilDone());

  ASSERT_OK_AND_ASSIGN(std::vector<float> c_host, c.CopyToHost(stream_.get()));
  EXPECT_EQ(c_host, expected);
}

INSTANTIATE_TEST_SUITE_P(
    All, XTileToFlyMatmulTest,
    ::testing::Values(
        MatmulCase{"Matmul", kMatmul, /*m=*/128, /*n=*/192, /*k=*/40,
                   /*lhs_k_first=*/false, /*rhs_n_first=*/false,
                   /*init=*/0.0f, /*blocks=*/6},
        MatmulCase{"TransposedMatmul", kTransposedMatmul, /*m=*/128,
                   /*n=*/192, /*k=*/40, /*lhs_k_first=*/true,
                   /*rhs_n_first=*/true, /*init=*/0.0f, /*blocks=*/12},
        MatmulCase{"MatmulFromOne", kMatmulFromOne, /*m=*/128, /*n=*/192,
                   /*k=*/40, /*lhs_k_first=*/false, /*rhs_n_first=*/false,
                   /*init=*/1.0f, /*blocks=*/6},
        MatmulCase{"TransposedMatmulWithATileThatSticksOut",
                   kMatmulWithPartialTiles, /*m=*/128, /*n=*/192, /*k=*/40,
                   /*lhs_k_first=*/true, /*rhs_n_first=*/true, /*init=*/0.0f,
                   /*blocks=*/8}),
    [](const ::testing::TestParamInfo<MatmulCase>& info) {
      return info.param.name;
    });

// The load paths through shared memory stage the operand whose K is
// contiguous in memory, which takes 16 of K per iteration. These are the
// products above with as much: A is staged in the first, B in the second.
TEST_F(XTileToFlyTest, MatchesHostMatmulThroughSharedMemory) {
  if (!HasCdna3Mfma()) {
    GTEST_SKIP() << "The lowering has a matrix instruction rule for gfx942 "
                 << "and gfx950 only, not for " << rocm_cc_.gfx_version();
  }
  // C[128,192] = A[128,80] * B[80,192], 16 of K per iteration, 5 iterations.
  const MatmulCase matmul = {
      "Matmul",
      absl::StrReplaceAll(kMatmul, {{"k_0 * 8", "k_0 * 16"},
                                    {"128x40", "128x80"},
                                    {"40x192", "80x192"},
                                    {"[64, 8]", "[64, 16]"},
                                    {"64x8xf32", "64x16xf32"},
                                    {"[8, 64]", "[16, 64]"},
                                    {"8x64xf32", "16x64xf32"}}),
      /*m=*/128,
      /*n=*/192,
      /*k=*/80,
      /*lhs_k_first=*/false,
      /*rhs_n_first=*/false,
      /*init=*/0.0f,
      /*blocks=*/6};
  // C[128,192] = transpose(A[160,128]) * transpose(B[192,160]), 16 of K per
  // iteration, 10 iterations.
  const MatmulCase transposed = {
      "TransposedMatmul",
      absl::StrReplaceAll(kTransposedMatmul, {{"k_0 * 4", "k_0 * 16"},
                                              {"40x128", "160x128"},
                                              {"192x40", "192x160"},
                                              {"[4, 32]", "[16, 32]"},
                                              {"<4x32xf32", "<16x32xf32"},
                                              {"[64, 4]", "[64, 16]"},
                                              {"64x4xf32", "64x16xf32"}}),
      /*m=*/128,
      /*n=*/192,
      /*k=*/160,
      /*lhs_k_first=*/true,
      /*rhs_n_first=*/true,
      /*init=*/0.0f,
      /*blocks=*/12};
  for (const MatmulCase& matmul_case : {matmul, transposed}) {
    for (FlyLoadPath load_path :
         {FlyLoadPath::kSharedMemory, FlyLoadPath::kSharedMemoryInterleaved}) {
      SCOPED_TRACE(
          absl::StrCat(matmul_case.name, load_path == FlyLoadPath::kSharedMemory
                                             ? ", shared memory"
                                             : ", shared memory, interleaved"));
      ExpectMatchesHostMatmul(matmul_case, load_path);
    }
  }
}

// A load path through shared memory is refused where nothing can be staged:
// the kernel would be the one of the direct load path. Here the tiles take 8
// of K per iteration, and a wave cannot fetch whole rows of that.
TEST_F(XTileToFlyTest, RefusesSharedMemoryForTilesThatCannotBeStaged) {
  ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                       Parse(kMatmul));

  EXPECT_THAT(LowerXTileToFly(*module, se::RocmComputeCapability("gfx950"),
                              FlyLoadPath::kSharedMemory),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("has no operand that can go through shared "
                                 "memory")));

  auto entries = module->getOps<xtile::EntryFuncOp>();
  EXPECT_EQ(std::distance(entries.begin(), entries.end()), 1);
  EXPECT_TRUE(module->getOps<mlir::gpu::GPUModuleOp>().empty());
}

// What is not supported must not get as far as a kernel that reads or writes
// outside its buffers. A tile along the contracted dimension that sticks out
// cannot be moved back inside as one along M or N is: with 38 of K in place
// of 40, the last tile of 4 reaches past the end of both operands. The
// function here does not mask what sticks out, as XLA's does, so the kernel
// would add what lies behind the matrices to the product.
TEST_F(XTileToFlyTest, RefusesUnmaskedPartialTilesAlongKAndKeepsTheModule) {
  const std::string xtile = absl::StrReplaceAll(
      kMatmulWithPartialTiles, {{"40x128", "38x128"}, {"192x40", "192x38"}});
  ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module, Parse(xtile));

  EXPECT_THAT(
      LowerXTileToFly(*module, se::RocmComputeCapability("gfx950")),
      StatusIs(absl::StatusCode::kUnimplemented,
               AllOf(HasSubstr("'xtile.extract' op may reach outside its "
                               "buffer in dimension 0: a tile of 4 at "
                               "offsets [0, 36] in a dimension of 38"),
                     HasSubstr("leaves out what sticks out along the "
                               "contracted dimension where the function "
                               "masks it"))));

  auto entries = module->getOps<xtile::EntryFuncOp>();
  EXPECT_EQ(std::distance(entries.begin(), entries.end()), 1);
  EXPECT_TRUE(module->getOps<mlir::gpu::GPUModuleOp>().empty());
}

TEST_F(XTileToFlyTest, RefusesChipWithoutMatrixInstructionRule) {
  ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                       Parse(kMatmul));

  EXPECT_THAT(LowerXTileToFly(*module, se::RocmComputeCapability("gfx1100")),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("no rule for f32 products on gfx1100")));
}

}  // namespace
}  // namespace xla::gpu
