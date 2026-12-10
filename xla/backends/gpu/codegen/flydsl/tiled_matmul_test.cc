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

// A matrix product written the way a lowering from xtile would have to write
// it: one output tile per block, a loop over the contracted dimension, and the
// tile-level steps "load a tile", "multiply and accumulate", "store a tile".
// How the threads of a block share a tile is not spelled out here; FlyDSL's
// layout ops (tiled MMA, tiled copy, gemm) derive it from the instruction and
// from how many instructions cover the tile.

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "flydsl/Dialect/Fly/IR/FlyDialect.h"
#include "xla/backends/gpu/codegen/flydsl/fly_ir_compiler.h"
#include "xla/backends/gpu/codegen/flydsl/fly_ir_test_base.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/kernel.h"
#include "xla/stream_executor/kernel_args.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/stream_executor/stream.h"

namespace xla::gpu {
namespace {

namespace se = ::stream_executor;
namespace fly = ::mlir::fly;

using ::testing::ElementsAre;

// C[m, n] = A[m, k] * B[k, n], all three row-major, f32.
struct MatmulShape {
  int m;
  int n;
  int k;
};

// One block computes a `kBlockM` x `kBlockN` tile of C, and consumes
// `kBlockK` of the contracted dimension per loop iteration.
constexpr int kBlockM = 64;
constexpr int kBlockN = 64;
constexpr int kBlockK = 8;

// The instruction, and how many of them run side by side in a block: 2 along
// M and 2 along N, each on its own wave of 64 threads.
constexpr char kMmaAtom[] =
    "!fly.mma_atom<!fly_rocdl.cdna3.mfma<16x16x4, (f32, f32) -> f32>>";
constexpr char kAtomLayout[] = "!fly.layout<(2,2,1):(1,2,0)>";
constexpr int kThreads = 4 * 64;
// What the instructions of one block cover together in one step.
constexpr int kMmaTileM = 2 * 16;
constexpr int kMmaTileN = 2 * 16;
constexpr int kMmaTileK = 4;

// Values a thread holds of a block's C tile.
constexpr int kAccumulatorValues = kBlockM * kBlockN / kThreads;

// The kernel's signature. FlyDSL names a matrix product's operands A (M x K),
// B (N x K) and C (M x N); the layouts say where element (i, j) of each is in
// its row-major buffer, which for B is the buffer of the K x N matrix.
std::string KernelSignature(const MatmulShape& shape) {
  return absl::StrCat(
      "\n    gpu.func @matmul(", "%a: !fly.memref<f32, global, (", shape.m, ",",
      shape.k, "):(", shape.k, ",1)>, ", "%b: !fly.memref<f32, global, (",
      shape.n, ",", shape.k, "):(1,", shape.n, ")>, ",
      "%c: !fly.memref<f32, global, (", shape.m, ",", shape.n, "):(", shape.n,
      ",1)>) kernel {\n      gpu.return\n    }\n");
}

// Fills in the body of the kernel.
class TiledMatmulBuilder {
 public:
  TiledMatmulBuilder(mlir::gpu::GPUFuncOp func, const MatmulShape& shape)
      : func_(func),
        shape_(shape),
        context_(func.getContext()),
        loc_(func.getLoc()),
        b_(context_) {
    // The context loads a registered dialect when the parser first meets it,
    // which is too late for ops that are created here.
    context_->loadDialect<mlir::arith::ArithDialect, fly::FlyDialect,
                          mlir::gpu::GPUDialect, mlir::scf::SCFDialect>();
    b_.setInsertionPoint(func.getBody().front().getTerminator());
  }

  void Build() {
    mlir::Type i32 = b_.getI32Type();
    mlir::Value thread = mlir::arith::IndexCastOp::create(
        b_, loc_, i32,
        mlir::gpu::ThreadIdOp::create(b_, loc_, mlir::gpu::Dimension::x));
    mlir::Value block = mlir::arith::IndexCastOp::create(
        b_, loc_, i32,
        mlir::gpu::BlockIdOp::create(b_, loc_, mlir::gpu::Dimension::x));

    // Which tile of C this block computes.
    mlir::Value tiles_along_n = ConstantI32(shape_.n / kBlockN);
    mlir::Value tile_m =
        mlir::arith::DivUIOp::create(b_, loc_, block, tiles_along_n);
    mlir::Value tile_n =
        mlir::arith::RemUIOp::create(b_, loc_, block, tiles_along_n);

    // The three matrices cut into tiles: ((tile), (number of tiles)).
    mlir::Value a_tiles = fly::ZippedDivideOp::create(
        b_, loc_, func_.getArgument(0), Tile(kBlockM, kBlockK));
    mlir::Value b_tiles = fly::ZippedDivideOp::create(
        b_, loc_, func_.getArgument(1), Tile(kBlockN, kBlockK));
    mlir::Value c_tiles = fly::ZippedDivideOp::create(
        b_, loc_, func_.getArgument(2), Tile(kBlockM, kBlockN));

    // The instruction, repeated over the threads of the block. Everything
    // about which thread holds which element follows from this value.
    mlir::Value mma_atom =
        fly::MakeMmaAtomOp::create(b_, loc_, ParseType(kMmaAtom));
    mlir::Value tiled_mma = fly::MakeTiledMmaOp::create(
        b_, loc_, mma_atom, Static(ParseType(kAtomLayout)), mlir::Value());
    auto tiled = mlir::cast<fly::TiledMmaType>(tiled_mma.getType()).getRef();

    // Copies of single f32 values, arranged so that each thread moves exactly
    // the elements the instruction wants it to hold.
    mlir::Value copy_atom = fly::MakeCopyAtomOp::create(
        b_, loc_, ParseType("!fly.copy_atom<!fly.universal_copy<32>, 32>"),
        int32_t{32});
    mlir::Value copy_a = fly::MakeTiledCopyOp::create(
        b_, loc_, copy_atom, Static(LayoutType(tiled.get_layoutA_TV())),
        Tile(kMmaTileM, kMmaTileK));
    mlir::Value copy_b = fly::MakeTiledCopyOp::create(
        b_, loc_, copy_atom, Static(LayoutType(tiled.get_layoutB_TV())),
        Tile(kMmaTileN, kMmaTileK));
    mlir::Value copy_c = fly::MakeTiledCopyOp::create(
        b_, loc_, copy_atom, Static(LayoutType(tiled.get_layoutC_TV())),
        Tile(kMmaTileM, kMmaTileN));
    mlir::Value thread_coord = fly::MakeIntTupleOp::create(
        b_, loc_, ParseType("!fly.int_tuple<?>"), mlir::ValueRange{thread});

    // This thread's share of one tile of A, B and C, in registers.
    mlir::Value zero = ConstantI32(0);
    mlir::Value c_tile = TileAt(b_, c_tiles, tile_m, tile_n);
    mlir::Value a_regs = fly::MmaMakeFragmentOp::create(
        b_, loc_, fly::MmaOperand::A, tiled_mma,
        TileAt(b_, a_tiles, tile_m, zero), mlir::IntegerAttr());
    mlir::Value b_regs = fly::MmaMakeFragmentOp::create(
        b_, loc_, fly::MmaOperand::B, tiled_mma,
        TileAt(b_, b_tiles, tile_n, zero), mlir::IntegerAttr());
    mlir::Value c_regs = fly::MmaMakeFragmentOp::create(
        b_, loc_, fly::MmaOperand::C, tiled_mma, c_tile, mlir::IntegerAttr());

    // The accumulator starts at zero.
    mlir::VectorType accumulator_type =
        mlir::VectorType::get({kAccumulatorValues}, b_.getF32Type());
    mlir::Value zeros = mlir::arith::ConstantOp::create(
        b_, loc_,
        mlir::DenseElementsAttr::get(accumulator_type, llvm::APFloat(0.0f)));
    fly::MemRefStoreVecOp::create(b_, loc_, zeros, c_regs);

    // The loop over the contracted dimension: load a tile of A and of B,
    // multiply, and add to the accumulator.
    mlir::Value first = mlir::arith::ConstantIndexOp::create(b_, loc_, 0);
    mlir::Value last =
        mlir::arith::ConstantIndexOp::create(b_, loc_, shape_.k / kBlockK);
    mlir::Value step = mlir::arith::ConstantIndexOp::create(b_, loc_, 1);
    mlir::scf::ForOp::create(
        b_, loc_, first, last, step, mlir::ValueRange{},
        [&](mlir::OpBuilder& body, mlir::Location loc, mlir::Value index,
            mlir::ValueRange) {
          mlir::Value k =
              mlir::arith::IndexCastOp::create(body, loc, i32, index);
          mlir::Value a_tile = TileAt(body, a_tiles, tile_m, k);
          mlir::Value b_tile = TileAt(body, b_tiles, tile_n, k);
          fly::CopyOp::create(
              body, loc, copy_atom,
              fly::TiledCopyPartitionSrcOp::create(body, loc, copy_a, a_tile,
                                                   thread_coord),
              fly::TiledCopyRetileOp::create(body, loc, copy_a, a_regs),
              mlir::Value());
          fly::CopyOp::create(
              body, loc, copy_atom,
              fly::TiledCopyPartitionSrcOp::create(body, loc, copy_b, b_tile,
                                                   thread_coord),
              fly::TiledCopyRetileOp::create(body, loc, copy_b, b_regs),
              mlir::Value());
          fly::GemmOp::create(body, loc, mma_atom, c_regs,
                              mlir::ValueRange{a_regs},
                              mlir::ValueRange{b_regs}, c_regs,
                              fly::GemmTraversalOrderAttr(), mlir::Value());
          mlir::scf::YieldOp::create(body, loc);
        });

    // Store the tile of C.
    fly::CopyOp::create(
        b_, loc_, copy_atom,
        fly::TiledCopyRetileOp::create(b_, loc_, copy_c, c_regs),
        fly::TiledCopyPartitionSrcOp::create(b_, loc_, copy_c, c_tile,
                                             thread_coord),
        mlir::Value());
  }

 private:
  mlir::Type ParseType(const std::string& text) {
    mlir::Type type = mlir::parseType(text, context_);
    CHECK(type) << "Cannot parse the type " << text;
    return type;
  }

  // A value that is fully described by its type.
  mlir::Value Static(mlir::Type type) {
    return fly::StaticOp::create(b_, loc_, type);
  }

  template <typename CoreLayout>
  mlir::Type LayoutType(const CoreLayout& layout) {
    return fly::LayoutType::get(context_,
                                fly::LayoutAttr::get(context_, layout));
  }

  // The divisor that cuts a matrix into `rows` x `columns` tiles.
  mlir::Value Tile(int rows, int columns) {
    return Static(
        ParseType(absl::StrCat("!fly.tile<[", rows, ":1|", columns, ":1]>")));
  }

  // Tile (`row`, `column`) of a matrix that was cut into tiles.
  mlir::Value TileAt(mlir::OpBuilder& b, mlir::Value tiles, mlir::Value row,
                     mlir::Value column) {
    mlir::Value coord = fly::MakeIntTupleOp::create(
        b, loc_, ParseType("!fly.int_tuple<(*,(?,?))>"),
        mlir::ValueRange{row, column});
    return fly::SliceOp::create(b, loc_, tiles, coord);
  }

  mlir::Value ConstantI32(int32_t value) {
    return mlir::arith::ConstantOp::create(b_, loc_,
                                           b_.getI32IntegerAttr(value));
  }

  mlir::gpu::GPUFuncOp func_;
  MatmulShape shape_;
  mlir::MLIRContext* context_;
  mlir::Location loc_;
  mlir::OpBuilder b_;
};

class TiledMatmulTest : public FlyIrDeviceTest {
 protected:
  // Returns the module with the matmul kernel for `shape`.
  absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> BuildKernel(
      const MatmulShape& shape) {
    ABSL_ASSIGN_OR_RETURN(mlir::OwningOpRef<mlir::ModuleOp> module,
                          ParseKernels(KernelSignature(shape), rocm_cc_));
    mlir::gpu::GPUFuncOp func;
    module->walk([&](mlir::gpu::GPUFuncOp op) { func = op; });
    if (!func) {
      return absl::InternalError("The module holds no gpu.func");
    }
    TiledMatmulBuilder(func, shape).Build();
    if (mlir::failed(mlir::verify(*module))) {
      return absl::InternalError("The matmul kernel does not verify");
    }
    return module;
  }
};

TEST_F(TiledMatmulTest, MatchesHostMatmulOnDevice) {
  if (!HasCdna3Mfma()) {
    GTEST_SKIP() << "The kernel uses FlyDSL's CDNA3 MFMA instruction, which "
                 << rocm_cc_.gfx_version() << " does not have";
  }
  // 2 x 3 tiles of C and 5 loop iterations, all different so that a swapped
  // index shows.
  const MatmulShape shape = {2 * kBlockM, 3 * kBlockN, 5 * kBlockK};
  ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                       BuildKernel(shape));
  std::string fly_ir;
  llvm::raw_string_ostream(fly_ir) << *module;
  LOG(INFO) << "Fly IR of the kernel:\n" << fly_ir;

  ASSERT_OK_AND_ASSIGN(FlyDslBinary binary, CompileFlyIr(*module, rocm_cc_));
  EXPECT_THAT(binary.kernel_names, ElementsAre("matmul"));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Kernel> kernel,
                       LoadKernel(std::move(binary), "matmul", /*arity=*/3));

  // Small integers, so that the result is exact in f32.
  std::vector<float> a_host(shape.m * shape.k), b_host(shape.k * shape.n),
      expected(shape.m * shape.n, 0.0f);
  for (int m = 0; m < shape.m; ++m) {
    for (int k = 0; k < shape.k; ++k) {
      a_host[m * shape.k + k] = static_cast<float>((3 * m + 5 * k) % 7 - 3);
    }
  }
  for (int k = 0; k < shape.k; ++k) {
    for (int n = 0; n < shape.n; ++n) {
      b_host[k * shape.n + n] = static_cast<float>((k + 3 * n) % 5 - 2);
    }
  }
  for (int m = 0; m < shape.m; ++m) {
    for (int n = 0; n < shape.n; ++n) {
      for (int k = 0; k < shape.k; ++k) {
        expected[m * shape.n + n] +=
            a_host[m * shape.k + k] * b_host[k * shape.n + n];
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
  const int blocks = (shape.m / kBlockM) * (shape.n / kBlockN);
  ASSERT_OK(kernel->Launch(se::ThreadDim(kThreads), se::BlockDim(blocks),
                           /*cluster_dims=*/std::nullopt, stream_.get(),
                           *se::PackKernelArgs(args, /*shmem_bytes=*/0)));
  ASSERT_OK(stream_->BlockHostUntilDone());

  ASSERT_OK_AND_ASSIGN(std::vector<float> c_host, c.CopyToHost(stream_.get()));
  EXPECT_EQ(c_host, expected);
}

}  // namespace
}  // namespace xla::gpu
