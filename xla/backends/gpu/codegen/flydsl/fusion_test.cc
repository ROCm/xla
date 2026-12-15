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

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <ostream>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/casts.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "xla/array2d.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/runtime/custom_kernel_thunk.h"
#include "xla/backends/gpu/runtime/gpu_executable.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/backends/gpu/tests/gpu_pjrt_codegen_test.h"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/dump.h"
#include "xla/service/executable.h"
#include "xla/shape.h"
#include "xla/tests/hlo_interpreter_reference_mixin.h"
#include "xla/tsl/platform/env.h"
#include "xla/xla.pb.h"
#include "tsl/platform/path.h"

namespace xla::gpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::StartsWith;

// The inputs below are small integers, so every sum is exact in f32 whatever
// the order of the additions, and the kernel has to match the interpreter bit
// for bit.
constexpr ErrorSpec kExactMatch{/*aabs=*/0, /*arel=*/0};

// The kernels that the lowering to Fly IR generates use one arrangement of
// matrix instructions, which takes this many threads.
constexpr int64_t kThreadsPerBlock = 256;

// C[m,n] = A * B as a fusion of the FlyDSL kind. A is [m,k], or [k,m] if
// `lhs_k_first`; B is [k,n], or [n,k] if `rhs_n_first`. One block computes a
// `tile_m` x `tile_n` tile of C, `tile_k` of k per loop iteration, and loads
// its tiles as `load_path` says (a FlyDslGemmConfig.LoadPath).
struct Matmul {
  std::string name;
  int64_t m = 0;
  int64_t k = 0;
  int64_t n = 0;
  bool lhs_k_first = false;
  bool rhs_n_first = false;
  int64_t tile_m = 0;
  int64_t tile_n = 0;
  int64_t tile_k = 0;
  std::string load_path = "LOAD_PATH_DIRECT";

  int64_t lhs_rows() const { return lhs_k_first ? k : m; }
  int64_t lhs_columns() const { return lhs_k_first ? m : k; }
  int64_t rhs_rows() const { return rhs_n_first ? n : k; }
  int64_t rhs_columns() const { return rhs_n_first ? k : n; }
  // A tile size that does not divide M or N takes one tile more.
  int64_t blocks() const {
    return ((m + tile_m - 1) / tile_m) * ((n + tile_n - 1) / tile_n);
  }

  friend std::ostream& operator<<(std::ostream& os, const Matmul& matmul) {
    return os << matmul.name;
  }
};

// What a fusion computes around its product, the way XLA's GemmFusion pass
// forms it.
struct Fusing {
  std::string name;
  // The parameters of the fusion in their order: `a` and `b` are the
  // operands of the product, and `x` is one more operand, of type `x_type`.
  // XLA does not keep the operands of the product first.
  std::vector<std::string> parameters = {"a", "b"};
  // "$row", one value for every column of C; "$column", one for every row;
  // or "$out", the shape of C.
  std::string x_type;
  // Computes `ROOT root` from the parameters. `$lhs`, `$rhs`, `$out`, `$row`
  // and `$column` are the types of A, of B, of C, of a row and of a column
  // of C; `$shape` is the dimensions of C; `$dot` is the attributes of the
  // dot: what it contracts over, and its tile of K.
  std::string body;

  friend std::ostream& operator<<(std::ostream& os, const Fusing& fusing) {
    return os << fusing.name;
  }
};

// The product alone.
Fusing Plain() {
  return {.name = "Plain", .body = "  ROOT root = $out dot(a, b), $dot"};
}

// A module whose entry computation is one fusion of the FlyDSL kind that
// computes `fusing` around `matmul`. The fusion says how to tile itself the
// way a Triton fusion does: the tile of the output in the block-level config,
// the tile of k on the dot.
std::string ToHlo(const Matmul& matmul, const Fusing& fusing = Plain()) {
  const std::vector<std::pair<std::string, std::string>> types = {
      {"$lhs",
       absl::StrCat("f32[", matmul.lhs_rows(), ",", matmul.lhs_columns(), "]")},
      {"$rhs",
       absl::StrCat("f32[", matmul.rhs_rows(), ",", matmul.rhs_columns(), "]")},
      {"$out", absl::StrCat("f32[", matmul.m, ",", matmul.n, "]")},
      {"$shape", absl::StrCat(matmul.m, ",", matmul.n)},
      {"$row", absl::StrCat("f32[", matmul.n, "]")},
      {"$column", absl::StrCat("f32[", matmul.m, "]")},
      {"$dot",
       absl::StrCat("lhs_contracting_dims={", matmul.lhs_k_first ? 0 : 1,
                    "}, rhs_contracting_dims={", matmul.rhs_n_first ? 1 : 0,
                    "}, algorithm=dot_f32_f32_f32, "
                    "backend_config={sizes:[",
                    matmul.tile_k, "]}")}};
  std::string fusion_parameters;
  std::string entry_parameters;
  std::string arguments;
  for (size_t i = 0; i < fusing.parameters.size(); ++i) {
    const std::string& name = fusing.parameters[i];
    const std::string type = name == "a"   ? "$lhs"
                             : name == "b" ? "$rhs"
                                           : fusing.x_type;
    absl::StrAppend(&fusion_parameters, "  ", name, " = ", type, " parameter(",
                    i, ")\n");
    absl::StrAppend(&entry_parameters, "  entry.", name, " = ", type,
                    " parameter(", i, ")\n");
    absl::StrAppend(&arguments, i == 0 ? "" : ", ", "entry.", name);
  }
  return absl::StrReplaceAll(
      absl::Substitute(
          R"(
fusion {
$0$1
}

ENTRY main {
$2  ROOT fusion = $$out fusion($3),
    kind=kCustom, calls=fusion, backend_config={
      "fusion_backend_config":{
        "kind":"__flydsl",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["$4","$5"]}],
          "num_warps":"4",
          "num_ctas":"1",
          "num_stages":"1"},
        "flydsl_gemm_config":{"load_path":"$6"}}}
})",
          fusion_parameters, fusing.body, entry_parameters, arguments,
          matmul.tile_m, matmul.tile_n, matmul.load_path),
      types);
}

// The product that the other tests of this directory compute from Fly IR and
// from XTile text: C[128,192] = A[128,40] * B[40,192] in six 64x64 tiles.
Matmul ReferenceMatmul() {
  return {.name = "Reference",
          .m = 128,
          .k = 40,
          .n = 192,
          .tile_m = 64,
          .tile_n = 64,
          .tile_k = 8};
}

// A matrix of small integers. They are random so that a tile that is read
// from or written to the wrong place cannot go unnoticed, as it could with a
// pattern that repeats.
Literal RandomIntegerMatrix(int64_t rows, int64_t columns, uint32_t seed) {
  std::minstd_rand generator(seed);
  std::uniform_int_distribution<int> distribution(-8, 8);
  Array2D<float> values(rows, columns);
  for (int64_t row = 0; row < rows; ++row) {
    for (int64_t column = 0; column < columns; ++column) {
      values(row, column) = static_cast<float>(distribution(generator));
    }
  }
  return LiteralUtil::CreateR2FromArray2D(values);
}

// The same for an f32 array of `shape`, a vector or a matrix.
Literal RandomIntegers(const Shape& shape, uint32_t seed) {
  if (shape.dimensions().size() == 2) {
    return RandomIntegerMatrix(shape.dimensions(0), shape.dimensions(1), seed);
  }
  std::minstd_rand generator(seed);
  std::uniform_int_distribution<int> distribution(-8, 8);
  std::vector<float> values(shape.dimensions(0));
  for (float& value : values) {
    value = static_cast<float>(distribution(generator));
  }
  return LiteralUtil::CreateR1<float>(values);
}

// Tests that compile fusions of the FlyDSL kind with the GPU compiler, the way
// a JAX program's fusions are compiled, and run them on the device.
//
// Nothing gives a fusion this kind yet, so the tests write it by hand, and
// they skip the HLO passes, which would rewrite a hand-written fusion and
// route it to another emitter.
class FlyDslFusionTest
    : public HloInterpreterReferenceMixin<GpuPjRtCodegenTest> {
 protected:
  absl::StatusOr<std::unique_ptr<Executable>> Compile(
      absl::string_view hlo_text) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> module,
                          ParseAndReturnVerifiedModule(hlo_text));
    return CompileToExecutable(std::move(module),
                               /*run_optimization_passes=*/false);
  }

  // Compiles `hlo_text` and returns its thunks, which must all launch a
  // custom kernel.
  absl::StatusOr<std::vector<const CustomKernelThunk*>>
  CompileToCustomKernelThunks(absl::string_view hlo_text,
                              std::unique_ptr<Executable>* executable) {
    ABSL_ASSIGN_OR_RETURN(*executable, Compile(hlo_text));
    auto* gpu_executable = absl::down_cast<GpuExecutable*>(executable->get());
    std::vector<const CustomKernelThunk*> custom_kernel_thunks;
    for (const auto& thunk : gpu_executable->thunk_executor().thunks()) {
      const auto* custom_kernel_thunk =
          dynamic_cast<const CustomKernelThunk*>(thunk.get());
      if (custom_kernel_thunk == nullptr) {
        return absl::InternalError(
            absl::StrCat("expected a CustomKernelThunk, got ",
                         Thunk::KindToString(thunk->kind())));
      }
      custom_kernel_thunks.push_back(custom_kernel_thunk);
    }
    return custom_kernel_thunks;
  }

  // Compiles `hlo_text` and returns its only thunk.
  absl::StatusOr<const CustomKernelThunk*> CompileToSingleCustomKernelThunk(
      absl::string_view hlo_text, std::unique_ptr<Executable>* executable) {
    ABSL_ASSIGN_OR_RETURN(std::vector<const CustomKernelThunk*> thunks,
                          CompileToCustomKernelThunks(hlo_text, executable));
    if (thunks.size() != 1) {
      return absl::InternalError(
          absl::StrCat("expected exactly one thunk, got ", thunks.size()));
    }
    return thunks.front();
  }

  // Runs `hlo_text` on the device with random small integers for its
  // parameters and compares the result with the HLO interpreter's.
  ::testing::AssertionResult RunAndCompareWithInterpreter(
      absl::string_view hlo_text) {
    absl::StatusOr<std::unique_ptr<VerifiedHloModule>> module =
        ParseAndReturnVerifiedModule(hlo_text);
    if (!module.ok()) {
      return ::testing::AssertionFailure() << module.status();
    }
    const HloComputation* entry = (*module)->entry_computation();
    std::vector<Literal> arguments;
    for (int i = 0; i < entry->num_parameters(); ++i) {
      arguments.push_back(RandomIntegers(
          entry->parameter_instruction(i)->shape(), /*seed=*/i + 1));
    }
    return RunAndCompareNoHloPasses(
        *std::move(module), LiteralUtil::MakePointers(arguments), kExactMatch);
  }
};

class FlyDslMatmulFusionTest : public FlyDslFusionTest,
                               public ::testing::WithParamInterface<Matmul> {};

// The fusion becomes one kernel launch with a block per output tile.
TEST_P(FlyDslMatmulFusionTest, CompilesToOneKernelLaunch) {
  const Matmul& matmul = GetParam();
  std::unique_ptr<Executable> executable;
  ASSERT_OK_AND_ASSIGN(
      const CustomKernelThunk* thunk,
      CompileToSingleCustomKernelThunk(ToHlo(matmul), &executable));

  EXPECT_EQ(thunk->kind(), Thunk::Kind::kCustomKernel);
  EXPECT_EQ(thunk->launch_dimensions(),
            LaunchDimensions(matmul.blocks(), kThreadsPerBlock));
}

TEST_P(FlyDslMatmulFusionTest, MatchesTheInterpreterOnDevice) {
  EXPECT_TRUE(RunAndCompareWithInterpreter(ToHlo(GetParam())));
}

// The products that every test of a kernel computes: between them they take
// every path of the lowering that depends on the shape of the product, on how
// its operands are stored and on how the kernel loads them.
std::vector<Matmul> Matmuls() {
  return {ReferenceMatmul(),
          // Both operands are stored with k the other way around.
          Matmul{.name = "TransposedOperands",
                 .m = 128,
                 .k = 40,
                 .n = 192,
                 .lhs_k_first = true,
                 .rhs_n_first = true,
                 .tile_m = 32,
                 .tile_n = 64,
                 .tile_k = 4},
          // The smallest product that the lowering takes: one block, one loop
          // iteration, one matrix instruction per wave.
          Matmul{.name = "OneTile",
                 .m = 32,
                 .k = 4,
                 .n = 32,
                 .tile_m = 32,
                 .tile_n = 32,
                 .tile_k = 4},
          // Two iterations: the kernel's loop, which runs them in pairs, has
          // nothing to run, and the first one is the one that is left over.
          Matmul{.name = "TwoIterations",
                 .m = 64,
                 .k = 32,
                 .n = 64,
                 .tile_m = 32,
                 .tile_n = 32,
                 .tile_k = 16},
          // A tile that is wider than it is tall, and more of k per iteration.
          Matmul{.name = "WideTiles",
                 .m = 256,
                 .k = 64,
                 .n = 256,
                 .tile_m = 64,
                 .tile_n = 128,
                 .tile_k = 16},
          // Tiles that divide neither M nor N. The last tile along each is
          // moved back inside its matrix and computes a part of its neighbour's
          // elements again.
          Matmul{.name = "TilesThatStickOut",
                 .m = 100,
                 .k = 40,
                 .n = 200,
                 .tile_m = 64,
                 .tile_n = 128,
                 .tile_k = 8},
          Matmul{.name = "TransposedOperandsAndTilesThatStickOut",
                 .m = 100,
                 .k = 40,
                 .n = 200,
                 .lhs_k_first = true,
                 .rhs_n_first = true,
                 .tile_m = 32,
                 .tile_n = 64,
                 .tile_k = 4},
          // A goes through shared memory: six iterations, of which the loop
          // runs four.
          Matmul{.name = "ThroughSharedMemory",
                 .m = 256,
                 .k = 96,
                 .n = 256,
                 .tile_m = 64,
                 .tile_n = 128,
                 .tile_k = 16,
                 .load_path = "LOAD_PATH_SHARED_MEMORY"},
          Matmul{.name = "ThroughSharedMemoryInterleaved",
                 .m = 256,
                 .k = 96,
                 .n = 256,
                 .tile_m = 64,
                 .tile_n = 128,
                 .tile_k = 16,
                 .load_path = "LOAD_PATH_SHARED_MEMORY_INTERLEAVED"},
          // B is stored [n,k], so that it goes through shared memory as well.
          Matmul{.name = "BothOperandsThroughSharedMemory",
                 .m = 128,
                 .k = 128,
                 .n = 192,
                 .rhs_n_first = true,
                 .tile_m = 64,
                 .tile_n = 64,
                 .tile_k = 32,
                 .load_path = "LOAD_PATH_SHARED_MEMORY_INTERLEAVED"},
          // Too few iterations for the loop to run at all: one, and two.
          Matmul{.name = "ThroughSharedMemoryInOneIteration",
                 .m = 64,
                 .k = 64,
                 .n = 64,
                 .tile_m = 32,
                 .tile_n = 32,
                 .tile_k = 64,
                 .load_path = "LOAD_PATH_SHARED_MEMORY"},
          Matmul{.name = "ThroughSharedMemoryInTwoIterations",
                 .m = 64,
                 .k = 64,
                 .n = 64,
                 .rhs_n_first = true,
                 .tile_m = 32,
                 .tile_n = 32,
                 .tile_k = 32,
                 .load_path = "LOAD_PATH_SHARED_MEMORY_INTERLEAVED"},
          // Tiles need not be powers of two, only multiples of what the matrix
          // instructions of a block cover.
          Matmul{.name = "TilesThatAreNoPowersOfTwo",
                 .m = 320,
                 .k = 40,
                 .n = 192,
                 .tile_m = 160,
                 .tile_n = 96,
                 .tile_k = 8},
          Matmul{.name = "TilesThatAreNoPowersOfTwoAndStickOut",
                 .m = 400,
                 .k = 64,
                 .n = 100,
                 .tile_m = 160,
                 .tile_n = 32,
                 .tile_k = 32,
                 .load_path = "LOAD_PATH_SHARED_MEMORY_INTERLEAVED"},
          Matmul{.name = "TransposedOperandsAndTilesThatAreNoPowersOfTwo",
                 .m = 100,
                 .k = 48,
                 .n = 400,
                 .lhs_k_first = true,
                 .rhs_n_first = true,
                 .tile_m = 96,
                 .tile_n = 224,
                 .tile_k = 16,
                 .load_path = "LOAD_PATH_SHARED_MEMORY"},
          // 7 matrix instructions side by side along N in every wave: the
          // kernel loads B for 4 of them at once, for 2, and for the last one.
          Matmul{.name = "TilesOfThreePartsAlongN",
                 .m = 64,
                 .k = 48,
                 .n = 448,
                 .tile_m = 32,
                 .tile_n = 224,
                 .tile_k = 16},
          // 5 of them, a tile that sticks out along N, and A through shared
          // memory.
          Matmul{.name = "TilesOfTwoPartsAlongNThatStickOut",
                 .m = 96,
                 .k = 64,
                 .n = 400,
                 .tile_m = 32,
                 .tile_n = 160,
                 .tile_k = 16,
                 .load_path = "LOAD_PATH_SHARED_MEMORY_INTERLEAVED"},
          Matmul{.name = "TilesThatStickOutThroughSharedMemory",
                 .m = 100,
                 .k = 80,
                 .n = 200,
                 .rhs_n_first = true,
                 .tile_m = 64,
                 .tile_n = 128,
                 .tile_k = 16,
                 .load_path = "LOAD_PATH_SHARED_MEMORY"},
          // K is not a multiple of its tile: what is left after the last whole
          // tile is multiplied after the loop. 44 leaves 4, one matrix
          // instruction along K.
          Matmul{.name = "TailOfOneInstructionAlongK",
                 .m = 128,
                 .k = 44,
                 .n = 192,
                 .tile_m = 64,
                 .tile_n = 64,
                 .tile_k = 8},
          // 43 leaves 3: less than a matrix instruction takes, so a part of
          // its threads load nothing.
          Matmul{.name = "TailOfLessThanAnInstructionAlongK",
                 .m = 128,
                 .k = 43,
                 .n = 192,
                 .tile_m = 64,
                 .tile_n = 64,
                 .tile_k = 8},
          // 1000 leaves 40 of a tile of 64: ten instructions, loaded 2 at a
          // time.
          Matmul{.name = "TailOfSeveralInstructionsAlongK",
                 .m = 64,
                 .k = 1000,
                 .n = 64,
                 .tile_m = 32,
                 .tile_n = 32,
                 .tile_k = 64},
          // 61 leaves 13 of a tile of 16: three instructions and one of which
          // a quarter exists, with both operands stored the other way around
          // and tiles that stick out along M and N.
          Matmul{.name = "TailOfInstructionsAndAPartWithTransposedOperands",
                 .m = 100,
                 .k = 61,
                 .n = 200,
                 .lhs_k_first = true,
                 .rhs_n_first = true,
                 .tile_m = 64,
                 .tile_n = 128,
                 .tile_k = 16},
          // The tile along K is larger than K: the tail is all there is.
          Matmul{.name = "TailWithoutALoop",
                 .m = 64,
                 .k = 6,
                 .n = 64,
                 .tile_m = 32,
                 .tile_n = 32,
                 .tile_k = 8},
          // A tail after a loop that stages A in shared memory, and one after
          // a loop that stages both operands and issues its memory instructions
          // among the matrix instructions.
          Matmul{.name = "TailAfterSharedMemory",
                 .m = 100,
                 .k = 91,
                 .n = 200,
                 .rhs_n_first = true,
                 .tile_m = 64,
                 .tile_n = 128,
                 .tile_k = 16,
                 .load_path = "LOAD_PATH_SHARED_MEMORY"},
          Matmul{.name = "TailAfterSharedMemoryInterleaved",
                 .m = 128,
                 .k = 150,
                 .n = 256,
                 .rhs_n_first = true,
                 .tile_m = 64,
                 .tile_n = 64,
                 .tile_k = 32,
                 .load_path = "LOAD_PATH_SHARED_MEMORY_INTERLEAVED"},
          // A tail of a part of an instruction where a thread holds B for
          // several instructions side by side along N: 5 of them per wave, as
          // a group of 4 and one more.
          Matmul{.name = "TailWithTilesOfTwoPartsAlongN",
                 .m = 96,
                 .k = 75,
                 .n = 400,
                 .tile_m = 32,
                 .tile_n = 160,
                 .tile_k = 16}};
}

INSTANTIATE_TEST_SUITE_P(Matmuls, FlyDslMatmulFusionTest,
                         ::testing::ValuesIn(Matmuls()),
                         [](const ::testing::TestParamInfo<Matmul>& info) {
                           return info.param.name;
                         });

// What XLA fuses into the kernel of a product, each with every product of
// Matmuls(): an operation around the product changes nothing about how the
// kernel multiplies, so it has to hold wherever the product does.
//
// The constants are small integers, like the inputs, so that the results
// stay exact.
std::vector<Fusing> Fusings() {
  return {
      // An operation on every element of the result, with a constant.
      {.name = "Relu", .body = R"(  dot = $out dot(a, b), $dot
  zero = f32[] constant(0)
  zeros = $out broadcast(zero), dimensions={}
  ROOT root = $out maximum(dot, zeros))"},
      {.name = "Negate", .body = R"(  dot = $out dot(a, b), $dot
  ROOT root = $out negate(dot))"},
      // Several of them, of which one uses the result twice.
      {.name = "SquareMinusOneTimesThree",
       .body = R"(  dot = $out dot(a, b), $dot
  square = $out multiply(dot, dot)
  one = f32[] constant(1)
  ones = $out broadcast(one), dimensions={}
  less = $out subtract(square, ones)
  three = f32[] constant(3)
  threes = $out broadcast(three), dimensions={}
  ROOT root = $out multiply(less, threes))"},
      // Operations whose values in between are not f32.
      {.name = "SelectPositive", .body = R"(  dot = $out dot(a, b), $dot
  zero = f32[] constant(0)
  zeros = $out broadcast(zero), dimensions={}
  positive = pred[$shape] compare(dot, zeros), direction=GT
  two = f32[] constant(2)
  twos = $out broadcast(two), dimensions={}
  ROOT root = $out select(positive, dot, twos))"},
      // An operand of one value for every column, repeated along the rows.
      {.name = "Bias",
       .parameters = {"a", "b", "x"},
       .x_type = "$row",
       .body = R"(  dot = $out dot(a, b), $dot
  bias = $out broadcast(x), dimensions={1}
  ROOT root = $out add(dot, bias))"},
      // The same with an operation after it. XLA puts the bias first.
      {.name = "BiasRelu",
       .parameters = {"x", "a", "b"},
       .x_type = "$row",
       .body = R"(  dot = $out dot(a, b), $dot
  bias = $out broadcast(x), dimensions={1}
  sum = $out add(dot, bias)
  zero = f32[] constant(0)
  zeros = $out broadcast(zero), dimensions={}
  ROOT root = $out maximum(sum, zeros))"},
      // An operand of one value for every row, repeated along the columns,
      // which is used twice.
      {.name = "ScaleAndShiftRows",
       .parameters = {"a", "x", "b"},
       .x_type = "$column",
       .body = R"(  dot = $out dot(a, b), $dot
  rows = $out broadcast(x), dimensions={0}
  scaled = $out multiply(dot, rows)
  ROOT root = $out subtract(scaled, rows))"},
      // An operation on an operand of the product, with a constant. XLA then
      // puts the other operand first.
      {.name = "ScaledOperand",
       .parameters = {"b", "a"},
       .body = R"(  factor = f32[] constant(3)
  factors = $lhs broadcast(factor), dimensions={}
  scaled = $lhs multiply(a, factors)
  ROOT root = $out dot(scaled, b), $dot)"},
      // Operations on both operands that make something else than zero of a
      // zero: where a tile sticks out along K, the product has zeros for
      // what sticks out, not what the operations make of zeros.
      {.name = "ShiftedOperands", .body = R"(  two = f32[] constant(2)
  twos = $lhs broadcast(two), dimensions={}
  shifted = $lhs add(a, twos)
  one = f32[] constant(1)
  ones = $rhs broadcast(one), dimensions={}
  moved = $rhs add(b, ones)
  negated = $rhs negate(moved)
  ROOT root = $out dot(shifted, negated), $dot)"},
      // An operand that an operation uses twice, with operations on the
      // result as well.
      {.name = "SquaredOperandBiasRelu",
       .parameters = {"x", "a", "b"},
       .x_type = "$row",
       .body = R"(  square = $lhs multiply(a, a)
  dot = $out dot(square, b), $dot
  bias = $out broadcast(x), dimensions={1}
  sum = $out add(dot, bias)
  zero = f32[] constant(0)
  zeros = $out broadcast(zero), dimensions={}
  ROOT root = $out maximum(sum, zeros))"},
  };
}

class FlyDslFusedProductTest
    : public FlyDslFusionTest,
      public ::testing::WithParamInterface<std::tuple<Fusing, Matmul>> {};

TEST_P(FlyDslFusedProductTest, MatchesTheInterpreterOnDevice) {
  const auto& [fusing, matmul] = GetParam();
  EXPECT_TRUE(RunAndCompareWithInterpreter(ToHlo(matmul, fusing)));
}

INSTANTIATE_TEST_SUITE_P(
    FusedProducts, FlyDslFusedProductTest,
    ::testing::Combine(::testing::ValuesIn(Fusings()),
                       ::testing::ValuesIn(Matmuls())),
    [](const ::testing::TestParamInfo<std::tuple<Fusing, Matmul>>& info) {
      return absl::StrCat(std::get<0>(info.param).name, "_",
                          std::get<1>(info.param).name);
    });

// Values that are not finite go through the fused operations as they go
// through the operations of the interpreter: a NaN stays one, also through a
// maximum and a comparison, and infinities keep their sign or cancel to a
// NaN. Every fused expression, with a NaN and both infinities in each of its
// operands. Where a NaN is expected any NaN will do, and every other value
// has to be the same.
TEST_F(FlyDslFusionTest, ComputesWithNanAndInfinityLikeTheInterpreter) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float infinity = std::numeric_limits<float>::infinity();
  const Matmul matmul = ReferenceMatmul();
  for (const Fusing& fusing : Fusings()) {
    SCOPED_TRACE(fusing.name);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                         ParseAndReturnVerifiedModule(ToHlo(matmul, fusing)));
    const HloComputation* entry = module->entry_computation();
    std::vector<Literal> arguments;
    for (int i = 0; i < entry->num_parameters(); ++i) {
      const Shape& shape = entry->parameter_instruction(i)->shape();
      Literal& argument =
          arguments.emplace_back(RandomIntegers(shape, /*seed=*/i + 1));
      // Each in another tile of C along the dimension that the operand has
      // of it, and in another step of the loop over K.
      if (shape.dimensions().size() == 2 && shape.dimensions(0) == matmul.m) {
        argument.Set<float>({3, 1}, nan);
        argument.Set<float>({70, 30}, infinity);
        argument.Set<float>({100, 12}, -infinity);
      } else if (shape.dimensions().size() == 2) {
        argument.Set<float>({2, 5}, nan);
        argument.Set<float>({17, 80}, infinity);
        argument.Set<float>({38, 150}, -infinity);
      } else {
        argument.Set<float>({10}, nan);
        argument.Set<float>({70}, infinity);
        argument.Set<float>({100}, -infinity);
      }
    }
    EXPECT_TRUE(RunAndCompareNoHloPasses(
        std::move(module), LiteralUtil::MakePointers(arguments), kExactMatch));
  }
}

// A multiplication and an addition that follow each other are two operations
// and round twice: the compiler must not make one fused multiply-add of
// them, which rounds once.
//
// Every element of the product is 4097. 4097 * 4097 = 2^24 + 8193 is halfway
// between two f32 values and rounds to 2^24 + 8192, and what is added to it
// is the negative of that: the result is 0 with two roundings and 1 with
// one. Once with the addend as a constant, once as an operand.
TEST_F(FlyDslFusionTest, RoundsAMultiplyAndAnAddSeparately) {
  const Matmul matmul = ReferenceMatmul();
  // A has 4097 in its first column and B ones in its first row.
  Array2D<float> a(matmul.m, matmul.k, 0.0f);
  for (int64_t row = 0; row < matmul.m; ++row) {
    a(row, 0) = 4097.0f;
  }
  Array2D<float> b(matmul.k, matmul.n, 3.0f);
  for (int64_t column = 0; column < matmul.n; ++column) {
    b(0, column) = 1.0f;
  }
  const Literal a_literal = LiteralUtil::CreateR2FromArray2D(a);
  const Literal b_literal = LiteralUtil::CreateR2FromArray2D(b);
  const Literal x_literal =
      LiteralUtil::CreateR1<float>(std::vector<float>(matmul.n, -16785408.0f));

  const std::vector<Fusing> fusings = {
      {.name = "Constant", .body = R"(  dot = $out dot(a, b), $dot
  factor = f32[] constant(4097)
  factors = $out broadcast(factor), dimensions={}
  scaled = $out multiply(dot, factors)
  shift = f32[] constant(-16785408)
  shifts = $out broadcast(shift), dimensions={}
  ROOT root = $out add(scaled, shifts))"},
      {.name = "Operand",
       .parameters = {"a", "b", "x"},
       .x_type = "$row",
       .body = R"(  dot = $out dot(a, b), $dot
  factor = f32[] constant(4097)
  factors = $out broadcast(factor), dimensions={}
  scaled = $out multiply(dot, factors)
  shifts = $out broadcast(x), dimensions={1}
  ROOT root = $out add(scaled, shifts))"},
  };
  for (const Fusing& fusing : fusings) {
    SCOPED_TRACE(fusing.name);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                         ParseAndReturnVerifiedModule(ToHlo(matmul, fusing)));
    std::vector<const Literal*> arguments = {&a_literal, &b_literal};
    if (fusing.parameters.size() == 3) {
      arguments.push_back(&x_literal);
    }
    ASSERT_OK_AND_ASSIGN(
        const Literal result,
        Execute(std::move(module), arguments, /*run_hlo_passes=*/false));
    EXPECT_THAT(result.data<float>(), Each(0.0f));
  }
}

// The thunk passes the kernel one device pointer per buffer, in the order of
// the kernel's parameters: the operands, then the output.
TEST_F(FlyDslFusionTest, PassesOperandsThenOutput) {
  std::unique_ptr<Executable> executable;
  ASSERT_OK_AND_ASSIGN(
      const CustomKernelThunk* thunk,
      CompileToSingleCustomKernelThunk(ToHlo(ReferenceMatmul()), &executable));

  EXPECT_EQ(thunk->arguments().size(), 3);
  EXPECT_THAT(thunk->written(), ElementsAre(false, false, true));
  EXPECT_EQ(thunk->shmem_bytes(), 0);
}

// The kernel is named after its fusion, which is how it shows up in a profile.
TEST_F(FlyDslFusionTest, NamesTheKernelAfterTheFusion) {
  std::unique_ptr<Executable> executable;
  ASSERT_OK_AND_ASSIGN(
      const CustomKernelThunk* thunk,
      CompileToSingleCustomKernelThunk(ToHlo(ReferenceMatmul()), &executable));

  EXPECT_EQ(thunk->custom_kernel_name(), "fusion");
}

// The kernel, its device code and its launch dimensions survive being written
// to a proto and read back, which ahead-of-time compilation relies on.
TEST_F(FlyDslFusionTest, RoundTripsThroughAProto) {
  std::unique_ptr<Executable> executable;
  ASSERT_OK_AND_ASSIGN(
      const CustomKernelThunk* thunk,
      CompileToSingleCustomKernelThunk(ToHlo(ReferenceMatmul()), &executable));

  ASSERT_OK_AND_ASSIGN(ThunkProto proto, thunk->ToProto());
  ASSERT_TRUE(proto.has_custom_kernel_thunk());

  auto* gpu_executable = absl::down_cast<GpuExecutable*>(executable.get());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CustomKernelThunk> restored,
                       CustomKernelThunk::FromProto(
                           thunk->thunk_info(), proto.custom_kernel_thunk(),
                           gpu_executable->allocations(),
                           /*devices_in_process=*/1));

  EXPECT_EQ(restored->custom_kernel_name(), thunk->custom_kernel_name());
  EXPECT_EQ(restored->launch_dimensions(), thunk->launch_dimensions());
  EXPECT_EQ(restored->shmem_bytes(), thunk->shmem_bytes());
  EXPECT_EQ(restored->arguments().size(), thunk->arguments().size());
  EXPECT_EQ(restored->written(), thunk->written());
}

// A fusion with one operand that is both sides of the product: the kernel
// takes two pointers, not three.
TEST_F(FlyDslFusionTest, MultipliesAMatrixWithItself) {
  constexpr absl::string_view kHloText = R"(
fusion {
  fdot.p0 = f32[64,64] parameter(0)
  ROOT fdot.root = f32[64,64] dot(fdot.p0, fdot.p0),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    algorithm=dot_f32_f32_f32, backend_config={sizes:[8]}
}

ENTRY main {
  entry.p0 = f32[64,64] parameter(0)
  ROOT fusion = f32[64,64] fusion(entry.p0),
    kind=kCustom, calls=fusion, backend_config={
      "fusion_backend_config":{
        "kind":"__flydsl",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["32","32"]}],
          "num_warps":"4",
          "num_ctas":"1",
          "num_stages":"1"}}}
})";
  std::unique_ptr<Executable> executable;
  ASSERT_OK_AND_ASSIGN(const CustomKernelThunk* thunk,
                       CompileToSingleCustomKernelThunk(kHloText, &executable));
  EXPECT_THAT(thunk->written(), ElementsAre(false, true));
  EXPECT_EQ(thunk->launch_dimensions(), LaunchDimensions(4, kThreadsPerBlock));
  EXPECT_TRUE(RunAndCompareWithInterpreter(kHloText));
}

// A module that needs both kernel generators: FlyDSL computes the product
// into a temporary buffer, and a kernel that Triton generates negates it.
TEST_F(FlyDslFusionTest, FeedsAFusionThatTritonCompiles) {
  constexpr absl::string_view kHloText = R"(
fusion {
  fdot.p0 = f32[128,40] parameter(0)
  fdot.p1 = f32[40,192] parameter(1)
  ROOT fdot.root = f32[128,192] dot(fdot.p0, fdot.p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    algorithm=dot_f32_f32_f32, backend_config={sizes:[8]}
}

triton_computation {
  p0 = f32[128,192] parameter(0)
  ROOT negate = f32[128,192] negate(p0)
}

ENTRY main {
  entry.p0 = f32[128,40] parameter(0)
  entry.p1 = f32[40,192] parameter(1)
  product = f32[128,192] fusion(entry.p0, entry.p1),
    kind=kCustom, calls=fusion, backend_config={
      "fusion_backend_config":{
        "kind":"__flydsl",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["64","64"]}],
          "num_warps":"4",
          "num_ctas":"1",
          "num_stages":"1"}}}
  ROOT negated = f32[128,192] fusion(product),
    kind=kCustom, calls=triton_computation, backend_config={
      "fusion_backend_config":{
        "kind":"__triton",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["4","192"]}],
          "num_warps":"4",
          "num_ctas":"1",
          "num_stages":"1"}}}
})";
  std::unique_ptr<Executable> executable;
  ASSERT_OK_AND_ASSIGN(std::vector<const CustomKernelThunk*> thunks,
                       CompileToCustomKernelThunks(kHloText, &executable));
  ASSERT_EQ(thunks.size(), 2);
  EXPECT_EQ(thunks[0]->profile_annotation(), "product");
  EXPECT_EQ(thunks[0]->launch_dimensions(),
            LaunchDimensions(6, kThreadsPerBlock));
  EXPECT_EQ(thunks[1]->profile_annotation(), "negated");
  EXPECT_TRUE(RunAndCompareWithInterpreter(kHloText));
}

// Two fusions of the same product in one module. $0 and $1 are the output
// tiles of the first and of the second, $2 is the load path of the second.
constexpr absl::string_view kTwoFusions = R"(
fusion.a {
  fdot.p0 = f32[128,40] parameter(0)
  fdot.p1 = f32[40,192] parameter(1)
  ROOT fdot.root = f32[128,192] dot(fdot.p0, fdot.p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    algorithm=dot_f32_f32_f32, backend_config={sizes:[8]}
}

fusion.b {
  fdot.p0 = f32[128,40] parameter(0)
  fdot.p1 = f32[40,192] parameter(1)
  ROOT fdot.root = f32[128,192] dot(fdot.p0, fdot.p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    algorithm=dot_f32_f32_f32, backend_config={sizes:[8]}
}

ENTRY main {
  entry.p0 = f32[128,40] parameter(0)
  entry.p1 = f32[40,192] parameter(1)
  a = f32[128,192] fusion(entry.p0, entry.p1),
    kind=kCustom, calls=fusion.a, backend_config={
      "fusion_backend_config":{
        "kind":"__flydsl",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":[$0]}],
          "num_warps":"4",
          "num_ctas":"1",
          "num_stages":"1"}}}
  b = f32[128,192] fusion(entry.p0, entry.p1),
    kind=kCustom, calls=fusion.b, backend_config={
      "fusion_backend_config":{
        "kind":"__flydsl",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":[$1]}],
          "num_warps":"4",
          "num_ctas":"1",
          "num_stages":"1"},
        "flydsl_gemm_config":{"load_path":"$2"}}}
  ROOT both = (f32[128,192], f32[128,192]) tuple(a, b)
})";

constexpr absl::string_view kTile64x64 = R"("64","64")";
constexpr absl::string_view kTile32x64 = R"("32","64")";
constexpr absl::string_view kDirect = "LOAD_PATH_DIRECT";
constexpr absl::string_view kSharedMemory = "LOAD_PATH_SHARED_MEMORY";

// Fusions that compute the same thing with the same tiling are compiled once.
TEST_F(FlyDslFusionTest, IdenticalFusionsShareAKernel) {
  const std::string hlo =
      absl::Substitute(kTwoFusions, kTile64x64, kTile64x64, kDirect);
  std::unique_ptr<Executable> executable;
  ASSERT_OK_AND_ASSIGN(std::vector<const CustomKernelThunk*> thunks,
                       CompileToCustomKernelThunks(hlo, &executable));
  ASSERT_EQ(thunks.size(), 2);

  EXPECT_EQ(thunks[0]->custom_kernel_name(), thunks[1]->custom_kernel_name());
  EXPECT_EQ(thunks[0]->launch_dimensions(), thunks[1]->launch_dimensions());
  EXPECT_TRUE(RunAndCompareWithInterpreter(hlo));
}

// The same computation with another tiling is another kernel: a fusion gets
// the tiling that it asks for, not the one that was compiled first.
TEST_F(FlyDslFusionTest, TilingIsPartOfTheKernelIdentity) {
  const std::string hlo =
      absl::Substitute(kTwoFusions, kTile64x64, kTile32x64, kDirect);
  std::unique_ptr<Executable> executable;
  ASSERT_OK_AND_ASSIGN(std::vector<const CustomKernelThunk*> thunks,
                       CompileToCustomKernelThunks(hlo, &executable));
  ASSERT_EQ(thunks.size(), 2);

  // The thunks are in the order of the schedule, which need not be the order
  // of the text. A thunk is annotated with the name of its fusion.
  const CustomKernelThunk* a = thunks[0];
  const CustomKernelThunk* b = thunks[1];
  if (a->profile_annotation() != "a") {
    std::swap(a, b);
  }
  ASSERT_EQ(a->profile_annotation(), "a");
  ASSERT_EQ(b->profile_annotation(), "b");

  EXPECT_NE(a->custom_kernel_name(), b->custom_kernel_name());
  EXPECT_EQ(a->launch_dimensions(), LaunchDimensions(6, kThreadsPerBlock));
  EXPECT_EQ(b->launch_dimensions(), LaunchDimensions(12, kThreadsPerBlock));
  EXPECT_TRUE(RunAndCompareWithInterpreter(hlo));
}

// So is the same computation and tiling with another load path. The product
// takes 16 of K per iteration here, which is what staging A needs.
TEST_F(FlyDslFusionTest, LoadPathIsPartOfTheKernelIdentity) {
  const std::string hlo = absl::StrReplaceAll(
      absl::Substitute(kTwoFusions, kTile64x64, kTile64x64, kSharedMemory),
      {{"128,40", "128,64"},
       {"40,192", "64,192"},
       {"sizes:[8]", "sizes:[16]"}});
  std::unique_ptr<Executable> executable;
  ASSERT_OK_AND_ASSIGN(std::vector<const CustomKernelThunk*> thunks,
                       CompileToCustomKernelThunks(hlo, &executable));
  ASSERT_EQ(thunks.size(), 2);

  EXPECT_NE(thunks[0]->custom_kernel_name(), thunks[1]->custom_kernel_name());
  EXPECT_EQ(thunks[0]->launch_dimensions(), thunks[1]->launch_dimensions());
  EXPECT_TRUE(RunAndCompareWithInterpreter(hlo));
}

// --xla_dump_to with --xla_dump_emitter_re=flydsl-fusion writes the fusion at
// each stage of its compilation.
TEST_F(FlyDslFusionTest, DumpsTheStagesOfTheCompilation) {
  const std::string dump_dir = ::testing::TempDir();

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(ToHlo(ReferenceMatmul())));
  DebugOptions& debug_options =
      module->mutable_config().mutable_debug_options();
  debug_options.set_xla_dump_to(dump_dir);
  debug_options.set_xla_dump_emitter_re("flydsl-fusion");

  auto read_dump =
      [&, id = module->unique_id(), name = module->name()](
          absl::string_view suffix) -> absl::StatusOr<std::string> {
    std::string contents;
    ABSL_RETURN_IF_ERROR(tsl::ReadFileToString(
        tsl::Env::Default(),
        tsl::io::JoinPath(dump_dir, FilenameFor(id, name, "", suffix)),
        &contents));
    return contents;
  };

  ASSERT_THAT(CompileToExecutable(std::move(module),
                                  /*run_optimization_passes=*/false),
              IsOk());

  EXPECT_THAT(read_dump("fusion.hlo"), IsOkAndHolds(HasSubstr("dot(")));
  EXPECT_THAT(read_dump("fusion.xtile.mlir"),
              IsOkAndHolds(AllOf(HasSubstr("xtile.entry_func @fusion"),
                                 HasSubstr("stablehlo.dot_general"))));
  EXPECT_THAT(read_dump("fusion.fly.mlir"),
              IsOkAndHolds(AllOf(HasSubstr("gpu.func @fusion"),
                                 HasSubstr("fly.make_tiled_mma"),
                                 Not(HasSubstr("xtile.")))));
  // The code object, an ELF file.
  EXPECT_THAT(read_dump("fusion.hsaco"), IsOkAndHolds(StartsWith("\177ELF")));
}

// What the lowering to Fly IR does not support is refused when the module is
// compiled, with the reason. The status is Unimplemented, which is how a
// caller that has another way to compile the fusion can tell this from a bug.
TEST_F(FlyDslFusionTest, RefusesTilesThatTheMatrixInstructionsDoNotCover) {
  Matmul matmul = ReferenceMatmul();
  matmul.tile_m = 16;
  EXPECT_THAT(Compile(ToHlo(matmul)),
              StatusIs(absl::StatusCode::kUnimplemented,
                       AllOf(HasSubstr("FlyDSL cannot compile the fusion"),
                             HasSubstr("Cannot lower the XTile function to a "
                                       "FlyDSL kernel"),
                             HasSubstr("the tiles must be a multiple of "
                                       "that"))));
}

// The contracted dimension has every size from 1 on: whatever is left after
// the whole tiles along it is multiplied after the loop. One tiling of the
// output, with every operand layout and every size of K up to three tiles.
//
// The layouts matter: a kernel that reads one place too many along K reads
// past the end of an operand that is stored with K first, which reads as
// zero, but reads the next row of one that is stored with K last. Only where
// both operands are stored with K last does the product show it.
TEST_F(FlyDslFusionTest, ContractsOverEverySizeOfK) {
  for (const bool lhs_k_first : {false, true}) {
    for (const bool rhs_n_first : {false, true}) {
      for (int64_t k = 1; k <= 24; ++k) {
        SCOPED_TRACE(absl::StrCat("k=", k, " lhs_k_first=", lhs_k_first,
                                  " rhs_n_first=", rhs_n_first));
        const Matmul matmul = {.name = "EverySizeOfK",
                               .m = 64,
                               .k = k,
                               .n = 96,
                               .lhs_k_first = lhs_k_first,
                               .rhs_n_first = rhs_n_first,
                               .tile_m = 32,
                               .tile_n = 64,
                               .tile_k = 8};
        EXPECT_TRUE(RunAndCompareWithInterpreter(ToHlo(matmul)));
      }
    }
  }
}

TEST_F(FlyDslFusionTest, RefusesOtherElementTypes) {
  constexpr absl::string_view kHloText = R"(
fusion {
  fdot.p0 = bf16[128,40] parameter(0)
  fdot.p1 = bf16[40,192] parameter(1)
  ROOT fdot.root = f32[128,192] dot(fdot.p0, fdot.p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    algorithm=dot_bf16_bf16_f32, backend_config={sizes:[8]}
}

ENTRY main {
  entry.p0 = bf16[128,40] parameter(0)
  entry.p1 = bf16[40,192] parameter(1)
  ROOT fusion = f32[128,192] fusion(entry.p0, entry.p1),
    kind=kCustom, calls=fusion, backend_config={
      "fusion_backend_config":{
        "kind":"__flydsl",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["64","64"]}],
          "num_warps":"4",
          "num_ctas":"1",
          "num_stages":"1"}}}
})";
  EXPECT_THAT(Compile(kHloText),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("supports only 1-D and 2-D f32 buffers")));
}

// An elementwise operation that is not plain arithmetic: it would take a
// function that the kernel is not linked with. XLA writes such an operation
// in MLIR's math dialect, which the XTile emitter needs loaded: without it
// the emitter crashed here.
TEST_F(FlyDslFusionTest, RefusesOperationsThatAreNotArithmetic) {
  constexpr absl::string_view kHloText = R"(
fusion {
  fdot.p0 = f32[128,40] parameter(0)
  fdot.p1 = f32[40,192] parameter(1)
  fdot.dot = f32[128,192] dot(fdot.p0, fdot.p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    algorithm=dot_f32_f32_f32, backend_config={sizes:[8]}
  ROOT fdot.root = f32[128,192] exponential(fdot.dot)
}

ENTRY main {
  entry.p0 = f32[128,40] parameter(0)
  entry.p1 = f32[40,192] parameter(1)
  ROOT fusion = f32[128,192] fusion(entry.p0, entry.p1),
    kind=kCustom, calls=fusion, backend_config={
      "fusion_backend_config":{
        "kind":"__flydsl",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["64","64"]}],
          "num_warps":"4",
          "num_ctas":"1",
          "num_stages":"1"}}}
})";
  EXPECT_THAT(Compile(kHloText),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("'math.exp' op is not supported")));
}

// The block-level config can ask for a block that computes several tiles one
// after another, which XTile expresses as a loop around the product.
TEST_F(FlyDslFusionTest, RefusesSeveralTilesPerBlock) {
  constexpr absl::string_view kHloText = R"(
fusion {
  fdot.p0 = f32[128,40] parameter(0)
  fdot.p1 = f32[40,192] parameter(1)
  ROOT fdot.root = f32[128,192] dot(fdot.p0, fdot.p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    algorithm=dot_f32_f32_f32, backend_config={sizes:[8]}
}

ENTRY main {
  entry.p0 = f32[128,40] parameter(0)
  entry.p1 = f32[40,192] parameter(1)
  ROOT fusion = f32[128,192] fusion(entry.p0, entry.p1),
    kind=kCustom, calls=fusion, backend_config={
      "fusion_backend_config":{
        "kind":"__flydsl",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["64","64"]}],
          "num_warps":"4",
          "num_ctas":"1",
          "num_stages":"1",
          "num_tiles_per_pid":2}}}
})";
  EXPECT_THAT(Compile(kHloText),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("Cannot lower the XTile function to a FlyDSL "
                                 "kernel")));
}

// A fusion without tile sizes is a mistake of whoever made it, not something
// that FlyDSL lacks.
TEST_F(FlyDslFusionTest, RequiresABlockLevelFusionConfig) {
  constexpr absl::string_view kHloText = R"(
fusion {
  fdot.p0 = f32[128,40] parameter(0)
  fdot.p1 = f32[40,192] parameter(1)
  ROOT fdot.root = f32[128,192] dot(fdot.p0, fdot.p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    algorithm=dot_f32_f32_f32, backend_config={sizes:[8]}
}

ENTRY main {
  entry.p0 = f32[128,40] parameter(0)
  entry.p1 = f32[40,192] parameter(1)
  ROOT fusion = f32[128,192] fusion(entry.p0, entry.p1),
    kind=kCustom, calls=fusion,
    backend_config={"fusion_backend_config":{"kind":"__flydsl"}}
})";
  EXPECT_THAT(Compile(kHloText),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("missing block_level_fusion_config")));
}

// A fusion that was refused leaves nothing behind that gets in the way of the
// next one.
TEST_F(FlyDslFusionTest, CompilesAfterARefusal) {
  Matmul refused = ReferenceMatmul();
  refused.tile_m = 16;
  ASSERT_THAT(Compile(ToHlo(refused)), Not(IsOk()));
  EXPECT_TRUE(RunAndCompareWithInterpreter(ToHlo(ReferenceMatmul())));
}

// What XLA fuses around a product and the lowering does not take yet. Each is
// refused, so that the fusion goes to another backend.
TEST_F(FlyDslFusionTest, RefusesFusedProductsThatAreNotSupportedYet) {
  const Fusing fusings[] = {
      // An operand of the product that is computed from two matrices.
      {.name = "SumOfTwoMatrices",
       .parameters = {"a", "b", "x"},
       .x_type = "$lhs",
       .body = R"(  sum = $lhs add(a, x)
  ROOT root = $out dot(sum, b), $dot)"},
      // An operand of the shape of the result.
      {.name = "Residual",
       .parameters = {"x", "a", "b"},
       .x_type = "$out",
       .body = R"(  dot = $out dot(a, b), $dot
  ROOT root = $out add(dot, x))"},
      // An operation on an operand that is not plain arithmetic.
      {.name = "ExpOfOperand", .body = R"(  exp = $lhs exponential(a)
  ROOT root = $out dot(exp, b), $dot)"},
  };
  for (const Fusing& fusing : fusings) {
    SCOPED_TRACE(fusing.name);
    EXPECT_THAT(Compile(ToHlo(ReferenceMatmul(), fusing)),
                StatusIs(absl::StatusCode::kUnimplemented,
                         HasSubstr("Cannot lower the XTile function to a "
                                   "FlyDSL kernel")));
  }
}

}  // namespace
}  // namespace xla::gpu
