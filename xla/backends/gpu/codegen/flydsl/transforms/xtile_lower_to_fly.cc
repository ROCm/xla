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
#include <array>
#include <cassert>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "flydsl/Dialect/Fly/IR/FlyDialect.h"
#include "flydsl/Dialect/FlyROCDL/IR/Dialect.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/backends/gpu/codegen/flydsl/compilation_pipeline.h"
#include "xla/backends/gpu/codegen/flydsl/transforms/passes.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_map.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"

namespace xla::gpu {

#define GEN_PASS_DEF_XTILELOWERTOFLYPASS
#include "xla/backends/gpu/codegen/flydsl/transforms/passes.h.inc"

namespace {

namespace fly = ::mlir::fly;
namespace se = ::stream_executor;

constexpr char kGpuModuleName[] = "fly_kernels";

// What every error says the lowering can do.
constexpr char kSupported[] =
    "the FlyDSL lowering handles a product of two f32 matrices: one loop "
    "that adds stablehlo.dot_general(xtile.extract, xtile.extract) to an "
    "accumulator, with elementwise arith operations on each tile and on "
    "constants before the product, then elementwise arith operations on the "
    "accumulator, on constants and on vectors that are repeated along the "
    "rows or the columns, and one xtile.insert";

// The most that one load or store instruction moves for a thread. It is a
// property of the instruction set that neither LLVM nor FlyDSL can be asked
// for: the widest buffer load and the widest store to shared memory are
// 128 bits.
constexpr int64_t kWidestCopyBits = 128;

// How many values of `type` a thread can move with one instruction.
int64_t MaxValuesAtOnce(mlir::Type type) {
  return kWidestCopyBits / type.getIntOrFloatBitWidth();
}

// The largest power of two that divides `count` and is at most `limit`.
int64_t LargestGroup(int64_t count, int64_t limit) {
  int64_t group = 1;
  while (group * 2 <= limit && count % (group * 2) == 0) {
    group *= 2;
  }
  return group;
}

// How a tile of an operand whose K is contiguous in memory gets to the
// registers of the matrix instructions: the `load_path` option of the pass.
enum class LoadPath {
  // Each thread loads the elements that its matrix instructions want from it.
  kDirect,
  // The operand is staged, see KernelEmitter::EmitStaging(). The memory
  // instructions of a step of the loop come before its matrix instructions.
  kSharedMemory,
  // The same, with the memory instructions of a step issued one by one among
  // its matrix instructions, see KernelEmitter::EmitInterleaving().
  kSharedMemoryInterleaved,
};

std::optional<LoadPath> ParseLoadPath(std::string_view name) {
  if (name == "direct") {
    return LoadPath::kDirect;
  }
  if (name == "shared_memory") {
    return LoadPath::kSharedMemory;
  }
  if (name == "shared_memory_interleaved") {
    return LoadPath::kSharedMemoryInterleaved;
  }
  return std::nullopt;
}

// The steps of the loop over the contracted dimension.
struct Steps {
  // The value of the induction variable in the first step, and by how much
  // it grows from one step to the next.
  int64_t first = 0;
  int64_t stride = 0;
  int64_t count = 0;
};

// Returns the steps of `loop`, or nullopt if its bounds are not constants.
std::optional<Steps> CountSteps(mlir::scf::ForOp loop) {
  llvm::APInt first;
  llvm::APInt end;
  llvm::APInt stride;
  if (!mlir::matchPattern(loop.getLowerBound(), mlir::m_ConstantInt(&first)) ||
      !mlir::matchPattern(loop.getUpperBound(), mlir::m_ConstantInt(&end)) ||
      !mlir::matchPattern(loop.getStep(), mlir::m_ConstantInt(&stride)) ||
      !stride.isStrictlyPositive()) {
    return std::nullopt;
  }
  Steps steps;
  steps.first = first.getSExtValue();
  steps.stride = stride.getSExtValue();
  const int64_t distance = end.getSExtValue() - steps.first;
  steps.count = distance > 0 ? (distance - 1) / steps.stride + 1 : 0;
  return steps;
}

// The matrix instruction that multiplies tiles, and how many of them a block
// runs side by side.
struct MmaRule {
  // E.g. !fly_rocdl.cdna3.mfma<16x16x4, (f32, f32) -> f32>.
  mlir::Type instruction;
  // What one instruction multiplies: M x K by K x N.
  int64_t m = 0;
  int64_t n = 0;
  int64_t k = 0;
  // Instructions along M and along N. Each runs on its own wave.
  int64_t repeat_m = 0;
  int64_t repeat_n = 0;
  // The threads that run one instruction together, a wave. Set with the type
  // of the instruction, which says it.
  int64_t wave_size = 0;

  // What the instructions of a block cover together in one step.
  int64_t tile_m() const { return m * repeat_m; }
  int64_t tile_n() const { return n * repeat_n; }
  int64_t threads() const { return repeat_m * repeat_n * wave_size; }
};

// The rule for f32 products, and so far the only one: the f32 matrix
// instruction that takes the most of K at once (MFMA 16x16x4), on four waves,
// two along M and two along N. Which instruction and how many waves is the
// design of the kernel, not a property of the chip; the chips are the ones
// that have the instruction. Returns nullopt for any other chip. The type of
// the instruction and the size of a wave are not set: they need a context,
// see SetF32Mfma().
std::optional<MmaRule> ChooseF32MmaRule(
    const se::RocmComputeCapability& rocm_cc) {
  if (!rocm_cc.gfx9_mi300_series()) {
    return std::nullopt;
  }
  MmaRule rule;
  rule.m = 16;
  rule.n = 16;
  rule.k = 4;
  rule.repeat_m = 2;
  rule.repeat_n = 2;
  return rule;
}

// Sets the type of the f32 matrix instruction of `rule`, and the size of a
// wave, which is the number of threads that FlyDSL says the instruction runs
// on. Returns false if FlyDSL does not say.
bool SetF32Mfma(mlir::MLIRContext* context, MmaRule& rule) {
  mlir::Type f32 = mlir::Float32Type::get(context);
  auto instruction = mlir::fly_rocdl::MmaOpCDNA3_MFMAType::get(
      context, rule.m, rule.n, rule.k, f32, f32, f32);
  auto threads = mlir::dyn_cast_or_null<fly::LayoutAttr>(
      mlir::cast<fly::MmaOpTypeInterface>(instruction).getThrLayout());
  if (!threads) {
    return false;
  }
  const auto size = mlir::fly::core::size(threads.getRef());
  if (!size.isStatic()) {
    return false;
  }
  rule.instruction = instruction;
  rule.wave_size = size.staticValue();
  return true;
}

// A tile that the epilogue reads from a buffer. For the element (m, n) of
// the tile of C it has the element of the buffer that lies m along the
// buffer's dimension `m_dim` and n along `n_dim` from where the tile starts.
// A dimension of C that the buffer has not is -1, and the tile repeats along
// it: a bias, one value for every column, has `n_dim` 0 and no `m_dim`.
struct TileOperand {
  xtile::ExtractTileOp extract;
  int m_dim = -1;
  int n_dim = -1;
};

// The parts of an XTile function that computes one tile of a matrix product:
//
//   accumulator = <constant>
//   for ...: accumulator += dot_general(ops(extract(lhs)), ops(extract(rhs)))
//   insert(epilogue(accumulator))
struct GemmRecipe {
  xtile::EntryFuncOp entry;
  mlir::scf::ForOp loop;
  xtile::ExtractTileOp lhs;
  xtile::ExtractTileOp rhs;
  // What the function computes from a tile that it reads to get the operand
  // of the product: the elementwise operations between the xtile.extract and
  // the product, in their order, and their result. No operations, and the
  // tile as it is read, where the function multiplies that. See
  // MatchOperandOps().
  std::vector<mlir::Operation*> lhs_ops;
  std::vector<mlir::Operation*> rhs_ops;
  mlir::Value lhs_operand;
  mlir::Value rhs_operand;
  mlir::stablehlo::DotGeneralOp dot;
  mlir::arith::AddFOp add;
  xtile::InsertTileOp insert;
  // What the function computes from the finished accumulator to get the tile
  // that it stores: the operations between the loop and the xtile.insert, in
  // their order. Empty if it stores the accumulator. See MatchEpilogue().
  std::vector<mlir::Operation*> epilogue;
  // The tiles that the epilogue reads from buffers, each under the value
  // that is the tile in the function.
  llvm::DenseMap<mlir::Value, TileOperand> operands;
  // What every element of the accumulator starts at.
  llvm::APFloat init = llvm::APFloat(0.0f);

  // FlyDSL names the operands of a product A (M x K), B (N x K) and C (M x N).
  // These say which dimension of the lhs and of the rhs buffer is which.
  std::array<int, 2> a_dims = {0, 1};
  std::array<int, 2> b_dims = {1, 0};
  int64_t tile_m = 0;
  int64_t tile_n = 0;
  int64_t tile_k = 0;
  // Whether some tile along M, along N would stick out of its matrices. The
  // kernel moves such a tile back so that it ends where the matrices end, see
  // MatchTiles().
  bool shift_m = false;
  bool shift_n = false;
  // Whether the function masks the tiles of both operands along K, see
  // MatchMask(), and how much of K is then left after the last whole tile
  // along it: the tail, which the kernel multiplies after its loop, see
  // MatchTail(). 0 if the tile size divides K.
  bool masked_k = false;
  int64_t tail_k = 0;

  MmaRule mma;
  // One block computes one tile of C.
  int64_t num_blocks = 0;
  // The shared memory (LDS) that a block may use on the chip that the kernel
  // is generated for, if the target says it. The kernel stages tiles of its
  // operands there, see KernelEmitter::EmitStaging().
  std::optional<int64_t> shared_memory_bytes;

  // The steps of the loop, if their number is known; without the step of the
  // tail.
  std::optional<Steps> steps;
  // How the kernel loads its tiles, and with a load path through shared
  // memory which operands it stages, see MatchStaging().
  LoadPath load_path = LoadPath::kDirect;
  bool stage_a = false;
  bool stage_b = false;
};

// How a wave stages its share of the tiles of an operand whose K is
// contiguous in memory, see KernelEmitter::EmitStaging(): the rows that its
// threads fetch with one instruction, and the shared memory that the copies
// of all waves of the block take.
struct StagingPlan {
  // How many values a thread moves with one instruction.
  int64_t width = 0;
  int64_t rows_at_once = 0;
  // How many instructions a thread takes to fetch its share of a tile.
  int64_t fetches = 0;
  int64_t bytes = 0;
};

// Returns the plan for tiles of `size` rows of `run` f32 values along K, of
// which a matrix instruction covers `strip` rows, `waves_along` instructions
// lie side by side along the rows, and `waves_across` waves of `wave_size`
// threads share each row. Returns nullopt for a tile that cannot be staged:
// a wave fetches as many values per thread as one instruction moves, whole
// rows at a time, and the rows of an instruction must take a whole number of
// such fetches.
std::optional<StagingPlan> PlanStaging(int64_t size, int64_t run, int64_t strip,
                                       int64_t waves_along,
                                       int64_t waves_across,
                                       int64_t wave_size) {
  StagingPlan plan;
  plan.width = kWidestCopyBits / (8 * int64_t{sizeof(float)});
  if (run % plan.width != 0 || (wave_size * plan.width) % run != 0) {
    return std::nullopt;
  }
  plan.rows_at_once = wave_size * plan.width / run;
  if (strip % plan.rows_at_once != 0 || size % (strip * waves_along) != 0) {
    return std::nullopt;
  }
  plan.fetches = size / waves_along / plan.rows_at_once;
  plan.bytes = waves_across * size * run * int64_t{sizeof(float)};
  return plan;
}

// The plans for A and for B of `r`.
std::optional<StagingPlan> PlanStagingOfA(const GemmRecipe& r) {
  return PlanStaging(r.tile_m, r.tile_k, r.mma.m, r.mma.repeat_m,
                     r.mma.repeat_n, r.mma.wave_size);
}
std::optional<StagingPlan> PlanStagingOfB(const GemmRecipe& r) {
  return PlanStaging(r.tile_n, r.tile_k, r.mma.n, r.mma.repeat_n,
                     r.mma.repeat_m, r.mma.wave_size);
}

// Scalar arithmetic that the kernel keeps as it is: where a tile starts, the
// bounds of the loop and the like.
bool IsIndexComputation(mlir::Operation& op) {
  if (!mlir::isa<ApplyIndexingOp>(op) &&
      op.getName().getDialectNamespace() != "arith") {
    return false;
  }
  auto is_scalar = [](mlir::Type type) {
    return type.isIndex() || type.isSignlessInteger() ||
           mlir::isa<mlir::FloatType>(type);
  };
  return op.getNumRegions() == 0 &&
         llvm::all_of(op.getOperandTypes(), is_scalar) &&
         llvm::all_of(op.getResultTypes(), is_scalar);
}

// A constant tensor. The lowering uses the ones that repeat one value: what
// the accumulator starts at, and the constants of the epilogue (see
// MatchSplatConstant()). Any other use is an operation that is rejected.
bool IsTileConstant(mlir::Operation& op) {
  return mlir::isa<mlir::arith::ConstantOp>(op) &&
         mlir::isa<mlir::RankedTensorType>(op.getResult(0).getType());
}

// Whether `value` is a tensor that repeats one constant, as XTile writes it:
// a constant tensor of one value, or the broadcast of a constant tensor of
// one element. Sets `element` to the constant.
bool MatchSplatConstant(mlir::Value value, mlir::Attribute& element) {
  if (auto broadcast =
          value.getDefiningOp<mlir::stablehlo::BroadcastInDimOp>()) {
    if (!broadcast.getBroadcastDimensions().empty()) {
      return false;
    }
    value = broadcast.getOperand();
  }
  mlir::DenseElementsAttr constant;
  if (!mlir::matchPattern(value, mlir::m_Constant(&constant)) ||
      !constant.isSplat()) {
    return false;
  }
  element = constant.getSplatValue<mlir::Attribute>();
  return true;
}

// Whether `op` computes every element of its results from the elements at
// the same place of its operands, with arithmetic that the kernel can keep
// as it is: an operation of the arith dialect on tensors of one static shape.
// The kernel runs such an operation on the values that a thread holds,
// whichever elements of a tile those are.
//
// Elementwise stablehlo operations become such operations in the pass that
// runs before this one (stablehlo-lower-to-arith), which is the one that the
// other XTile backends take their arithmetic from. What it leaves in
// stablehlo, or lowers to the math dialect, needs functions that a kernel
// would have to be linked with, and is not supported.
bool IsElementwise(mlir::Operation& op) {
  if (op.getName().getDialectNamespace() != "arith" ||
      !mlir::OpTrait::hasElementwiseMappableTraits(&op) ||
      op.getNumRegions() != 0 || op.getNumResults() == 0 ||
      op.getNumOperands() == 0) {
    return false;
  }
  auto shape =
      mlir::dyn_cast<mlir::RankedTensorType>(op.getOperand(0).getType());
  auto same_shape = [&](mlir::Type type) {
    auto tensor = mlir::dyn_cast<mlir::RankedTensorType>(type);
    return tensor && tensor.hasStaticShape() &&
           tensor.getShape() == shape.getShape() &&
           tensor.getElementType().isIntOrFloat();
  };
  return shape && llvm::all_of(op.getOperandTypes(), same_shape) &&
         llvm::all_of(op.getResultTypes(), same_shape);
}

mlir::LogicalResult MatchEntry(GemmRecipe& r) {
  xtile::EntryFuncOp entry = r.entry;
  if (entry.getScratchBufferCount() != 0 || entry.getHasSignalBuffer() ||
      entry.getHasRank()) {
    return entry.emitOpError()
           << "takes the buffers of a collective, but " << kSupported;
  }
  // The operands of the product and its result are matrices, which
  // MatchDot() and MatchTile() see to. A vector is an operand of the
  // epilogue, see MatchEpilogue().
  for (mlir::BlockArgument buffer : entry.getInputOutputBuffers()) {
    auto type = mlir::dyn_cast<mlir::MemRefType>(buffer.getType());
    if (!type || type.getRank() < 1 || type.getRank() > 2 ||
        !type.hasStaticShape() || !type.getElementType().isF32() ||
        !type.getLayout().isIdentity()) {
      return entry.emitOpError()
             << "takes a buffer of type " << buffer.getType()
             << ", but the FlyDSL lowering supports only 1-D and 2-D f32 "
                "buffers with a static shape";
    }
  }

  std::optional<Interval> tiles = GetRange(entry.getProgramId());
  if (!tiles.has_value() || tiles->lower != 0 || tiles->upper < 0 ||
      tiles->upper >= std::numeric_limits<int32_t>::max()) {
    return entry.emitOpError()
           << "does not say how many tiles there are: the tile id needs an "
              "xla.range that starts at 0";
  }
  r.num_blocks = tiles->upper + 1;
  return mlir::success();
}

// Finds the operations of the recipe, and rejects every operation that is
// neither one of them nor an index computation. What is between the loop and
// the xtile.insert is taken for the epilogue as it is; MatchEpilogue() checks
// it. What else is in the loop goes to `others`: MatchDot() checks that it
// computes the operands of the product.
mlir::LogicalResult CollectOps(GemmRecipe& r,
                               std::vector<xtile::ExtractTileOp>& extracts,
                               std::vector<mlir::scf::IfOp>& masks,
                               std::vector<mlir::Operation*>& others) {
  auto unsupported = [](mlir::Operation& op) -> mlir::LogicalResult {
    return op.emitOpError() << "is not supported here: " << kSupported;
  };

  for (mlir::Operation& op : r.entry.getBody().front()) {
    if (IsIndexComputation(op) || IsTileConstant(op) ||
        mlir::isa<xtile::EntryFuncReturnOp>(op)) {
      continue;
    }
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op); loop && !r.loop) {
      r.loop = loop;
      continue;
    }
    if (auto insert = mlir::dyn_cast<xtile::InsertTileOp>(op);
        insert && !r.insert) {
      r.insert = insert;
      continue;
    }
    if (r.loop && !r.insert) {
      r.epilogue.push_back(&op);
      continue;
    }
    return unsupported(op);
  }
  if (!r.loop || !r.insert) {
    return r.entry.emitOpError()
           << "has no " << (r.loop ? "xtile.insert" : "loop") << ": "
           << kSupported;
  }

  // The addition to the accumulator is the one whose sum the loop passes on.
  // Another one is an operation on an operand of the product. If the loop
  // passes on something else, the first addition is taken for it, and
  // MatchAccumulation() says what is wrong.
  mlir::Operation* yield = r.loop.getBody()->getTerminator();
  if (yield->getNumOperands() > 0) {
    r.add = yield->getOperand(0).getDefiningOp<mlir::arith::AddFOp>();
  }
  for (mlir::Operation& op : *r.loop.getBody()) {
    if (IsIndexComputation(op) || mlir::isa<mlir::scf::YieldOp>(op) ||
        &op == r.add.getOperation()) {
      continue;
    }
    if (auto add = mlir::dyn_cast<mlir::arith::AddFOp>(op); add && !r.add) {
      r.add = add;
      continue;
    }
    if (auto extract = mlir::dyn_cast<xtile::ExtractTileOp>(op)) {
      extracts.push_back(extract);
      continue;
    }
    if (auto dot = mlir::dyn_cast<mlir::stablehlo::DotGeneralOp>(op);
        dot && !r.dot) {
      r.dot = dot;
      continue;
    }
    // What may be the mask of a tile, see MatchMask(). MatchDot() rejects
    // every other use of an scf.if.
    if (auto mask = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
      masks.push_back(mask);
      continue;
    }
    others.push_back(&op);
  }
  if (!r.dot || !r.add) {
    return r.loop.emitOpError()
           << "does not accumulate a stablehlo.dot_general: " << kSupported;
  }
  return mlir::success();
}

// Checks that the loop does `accumulator += product`.
mlir::LogicalResult MatchAccumulation(GemmRecipe& r) {
  mlir::scf::ForOp loop = r.loop;
  if (loop.getNumRegionIterArgs() != 1) {
    return loop.emitOpError()
           << "must carry exactly one value, the accumulator: " << kSupported;
  }
  mlir::Value accumulator = loop.getRegionIterArg(0);
  mlir::Value product = r.dot.getResult();
  mlir::Value sum = r.add.getResult();
  mlir::Value yielded = loop.getBody()->getTerminator()->getOperand(0);
  const bool adds_product =
      (r.add.getLhs() == accumulator && r.add.getRhs() == product) ||
      (r.add.getLhs() == product && r.add.getRhs() == accumulator);
  if (!adds_product || yielded != sum || !accumulator.hasOneUse() ||
      !product.hasOneUse() || !sum.hasOneUse()) {
    return r.add.emitOpError()
           << "must add the product to the accumulator, and nothing else may "
              "use either: "
           << kSupported;
  }

  mlir::DenseElementsAttr init;
  if (!mlir::matchPattern(loop.getInitArgs()[0], mlir::m_Constant(&init)) ||
      !init.isSplat()) {
    return loop.emitOpError()
           << "must start the accumulator at a constant that repeats one "
              "value: "
           << kSupported;
  }
  r.init = init.getSplatValue<llvm::APFloat>();
  return mlir::success();
}

// Whether `value` is a tensor that repeats one scalar, as XTile writes it:
// a broadcast of a tensor of that one element. Sets `scalar` to it.
bool MatchSplat(mlir::Value value, mlir::Value& scalar) {
  auto broadcast = value.getDefiningOp<mlir::stablehlo::BroadcastInDimOp>();
  if (!broadcast || !broadcast.getBroadcastDimensions().empty()) {
    return false;
  }
  auto elements =
      broadcast.getOperand().getDefiningOp<mlir::tensor::FromElementsOp>();
  if (!elements || elements.getElements().size() != 1) {
    return false;
  }
  scalar = elements.getElements()[0];
  return true;
}

// Returns the tile that the loop reads and computes `operand` from, or null
// if `operand` is not computed from one tile: it is what an xtile.extract of
// the loop reads, or elementwise operations (see IsElementwise()) on that
// tile and on constants that repeat one value. Sets `ops` to the operations,
// in their order. Nothing else may use the tile or what is in between.
//
// The kernel runs such operations on the values that a thread holds of the
// tile, after it has loaded them, see KernelEmitter::EmitOperandOps().
xtile::ExtractTileOp MatchOperandOps(GemmRecipe& r, mlir::Value operand,
                                     std::vector<mlir::Operation*>& ops) {
  mlir::Block* body = r.loop.getBody();
  xtile::ExtractTileOp extract;
  llvm::SmallPtrSet<mlir::Operation*, 8> found;
  std::vector<mlir::Value> pending = {operand};
  while (!pending.empty()) {
    mlir::Value value = pending.back();
    pending.pop_back();
    mlir::Attribute constant;
    if (MatchSplatConstant(value, constant)) {
      continue;
    }
    mlir::Operation* op = value.getDefiningOp();
    if (op == nullptr || op->getBlock() != body) {
      return nullptr;
    }
    if (auto read = mlir::dyn_cast<xtile::ExtractTileOp>(op)) {
      if (extract && extract != read) {
        return nullptr;
      }
      extract = read;
      continue;
    }
    if (!IsElementwise(*op)) {
      return nullptr;
    }
    if (found.insert(op).second) {
      llvm::append_range(pending, op->getOperands());
    }
  }
  if (!extract) {
    return nullptr;
  }
  for (mlir::Operation& op : *body) {
    if (found.contains(&op)) {
      ops.push_back(&op);
    }
  }
  auto stays_inside = [&](mlir::Value value) {
    return value == operand ||
           llvm::all_of(value.getUsers(), [&](mlir::Operation* user) {
             return found.contains(user);
           });
  };
  if (!stays_inside(extract.getResult())) {
    return nullptr;
  }
  for (mlir::Operation* op : ops) {
    if (!llvm::all_of(op->getResults(), stays_inside)) {
      return nullptr;
    }
  }
  return extract;
}

// Returns the tile that `mask` is the mask of, or null after reporting why
// `mask` is not one. `k_dim` is the contracted dimension of the tile. The
// mask is of the operand of the product, which is the tile as the loop reads
// it or after operations: sets `operand` to it and `ops` to the operations,
// see MatchOperandOps().
//
// XLA lets the last tile along the contracted dimension stick out of its
// matrix where the tile size does not divide the dimension, and has the
// product take zeros for what sticks out:
//
//   tile = xtile.extract ...
//   operand = <operations on tile, or tile>
//   masked = if tile_index >= size / tile_size:
//     select(tile_index * tile_size + [0, 1, 2, ...] < size, operand, 0)
//   else:
//     operand
//
// where size is that of the dimension and tile_index is the induction
// variable of the loop. Every part of that is checked, because the kernel
// does not compute the mask: it leaves out what the mask zeroes, see
// KernelEmitter::EmitTail(). That the tile with index i starts at
// i * tile_size is MatchTail()'s to check.
xtile::ExtractTileOp MatchMask(GemmRecipe& r, mlir::scf::IfOp mask, int k_dim,
                               std::vector<mlir::Operation*>& ops,
                               mlir::Value& operand) {
  auto fail = [&](std::string_view why) -> xtile::ExtractTileOp {
    mask.emitOpError() << "is not the mask of a tile that sticks out of its "
                          "matrix along the contracted dimension: "
                       << std::string(why) << "; " << kSupported;
    return nullptr;
  };
  auto equals = [](mlir::Value value, int64_t expected) {
    llvm::APInt constant;
    return mlir::matchPattern(value, mlir::m_ConstantInt(&constant)) &&
           constant.getSExtValue() == expected;
  };
  auto is_tile_index = [&](mlir::Value value) {
    auto cast = value.getDefiningOp<mlir::arith::IndexCastOp>();
    return cast && cast.getIn() == r.loop.getInductionVar();
  };

  if (mask.getNumResults() != 1 || mask.elseBlock() == nullptr) {
    return fail("it does not choose between two tiles");
  }
  mlir::Block* unmasked = mask.elseBlock();
  if (&unmasked->front() != unmasked->getTerminator()) {
    return fail("a tile that fits is not passed on as it is");
  }
  operand = unmasked->getTerminator()->getOperand(0);
  xtile::ExtractTileOp extract = MatchOperandOps(r, operand, ops);
  if (!extract) {
    return fail(
        "what it masks is not a tile that the loop reads, as it is "
        "or after elementwise arith operations on it and on "
        "constants");
  }
  const int64_t size = extract.getBuffer().getType().getDimSize(k_dim);
  const int64_t tile_size = extract.getFullTileShape()[k_dim];

  auto select = mask.thenBlock()->getTerminator()->getOperand(0)
                    .getDefiningOp<mlir::arith::SelectOp>();
  // Zeros are the broadcast of a scalar zero, or of a constant tensor of one
  // zero: what a pass that folds constants makes of the former.
  auto is_zeros = [](mlir::Value value) {
    mlir::Value scalar;
    if (MatchSplat(value, scalar)) {
      return mlir::matchPattern(scalar, mlir::m_AnyZeroFloat());
    }
    mlir::Attribute constant;
    if (!MatchSplatConstant(value, constant)) {
      return false;
    }
    auto number = mlir::dyn_cast<mlir::FloatAttr>(constant);
    return number && number.getValue().isZero();
  };
  if (!select || select.getTrueValue() != operand ||
      !is_zeros(select.getFalseValue())) {
    return fail("it does not put zeros in place of elements of the tile");
  }
  auto kept =
      select.getCondition().getDefiningOp<mlir::stablehlo::BroadcastInDimOp>();
  if (!kept || kept.getBroadcastDimensions().size() != 1 ||
      kept.getBroadcastDimensions()[0] != k_dim) {
    return fail("it is not along the contracted dimension");
  }
  auto inside = kept.getOperand().getDefiningOp<mlir::arith::CmpIOp>();
  if (!inside || inside.getPredicate() != mlir::arith::CmpIPredicate::slt ||
      !equals(inside.getRhs(), size)) {
    return fail("it does not keep the elements before the end of the matrix");
  }
  auto indices = inside.getLhs().getDefiningOp<mlir::arith::AddIOp>();
  if (!indices) {
    return fail("it does not compare the indices of the elements");
  }
  mlir::Value counted = indices.getLhs();
  mlir::Value repeated = indices.getRhs();
  if (!counted.getDefiningOp<mlir::stablehlo::IotaOp>()) {
    std::swap(counted, repeated);
  }
  auto iota = counted.getDefiningOp<mlir::stablehlo::IotaOp>();
  mlir::Value tile_start;
  if (!iota || iota.getIotaDimension() != 0 ||
      !MatchSplat(repeated, tile_start)) {
    return fail("it does not compare the indices of the elements");
  }
  auto start = tile_start.getDefiningOp<mlir::arith::MulIOp>();
  if (!start || !is_tile_index(start.getLhs()) ||
      !equals(start.getRhs(), tile_size)) {
    return fail("the tiles do not start at multiples of their size");
  }

  auto sticks_out = mask.getCondition().getDefiningOp<mlir::arith::CmpIOp>();
  if (!sticks_out ||
      sticks_out.getPredicate() != mlir::arith::CmpIPredicate::sge ||
      !is_tile_index(sticks_out.getLhs())) {
    return fail("it does not start at a tile index");
  }
  // size / tile_size: the division, or what a pass that folds constants makes
  // of it.
  auto whole_tiles = sticks_out.getRhs().getDefiningOp<mlir::arith::DivSIOp>();
  const bool is_first_that_sticks_out =
      whole_tiles ? equals(whole_tiles.getLhs(), size) &&
                        equals(whole_tiles.getRhs(), tile_size)
                  : equals(sticks_out.getRhs(), size / tile_size);
  if (!is_first_that_sticks_out) {
    return fail("it does not start at the first tile that sticks out");
  }
  // Nothing but the mask may see the operand without it.
  for (mlir::Operation* user : operand.getUsers()) {
    if (!mask->isAncestor(user)) {
      return fail("its tile is used without it");
    }
  }
  return extract;
}

// Checks that the product is one that the matrix instruction computes, and
// picks the instruction.
mlir::LogicalResult MatchDot(GemmRecipe& r,
                             llvm::ArrayRef<xtile::ExtractTileOp> extracts,
                             llvm::ArrayRef<mlir::scf::IfOp> masks,
                             llvm::ArrayRef<mlir::Operation*> others,
                             const se::RocmComputeCapability& rocm_cc) {
  mlir::stablehlo::DotGeneralOp dot = r.dot;
  mlir::stablehlo::DotDimensionNumbersAttr dims = dot.getDotDimensionNumbers();
  if (!dims.getLhsBatchingDimensions().empty() ||
      !dims.getRhsBatchingDimensions().empty() ||
      dims.getLhsContractingDimensions().size() != 1 ||
      dims.getRhsContractingDimensions().size() != 1 ||
      dot.getLhs().getType().getRank() != 2 ||
      dot.getRhs().getType().getRank() != 2) {
    return dot.emitOpError()
           << "must multiply two matrices over one dimension; batch "
              "dimensions are not supported by the FlyDSL lowering";
  }

  auto is_f32 = [](mlir::Value value) {
    auto type = mlir::cast<mlir::RankedTensorType>(value.getType());
    return type.getElementType().isF32() && type.hasStaticShape();
  };
  bool f32_algorithm = true;
  if (std::optional<mlir::stablehlo::DotAlgorithmAttr> algorithm =
          dot.getAlgorithm()) {
    f32_algorithm = algorithm->getLhsPrecisionType().isF32() &&
                    algorithm->getRhsPrecisionType().isF32() &&
                    algorithm->getAccumulationType().isF32() &&
                    algorithm->getLhsComponentCount() == 1 &&
                    algorithm->getRhsComponentCount() == 1 &&
                    algorithm->getNumPrimitiveOperations() == 1;
  }
  if (!is_f32(dot.getLhs()) || !is_f32(dot.getRhs()) ||
      !is_f32(dot.getResult()) || !f32_algorithm) {
    return dot.emitOpError()
           << "must be a plain f32 product: f32 operands, an f32 result and "
              "no other dot algorithm than dot_f32_f32_f32";
  }

  const int lhs_k = dims.getLhsContractingDimensions()[0];
  const int rhs_k = dims.getRhsContractingDimensions()[0];
  r.a_dims = {1 - lhs_k, lhs_k};
  r.b_dims = {1 - rhs_k, rhs_k};

  // The operands are tiles that the loop reads, as they are or after
  // elementwise operations, both or neither behind the mask of the
  // contracted dimension.
  int num_masked = 0;
  bool mask_failed = false;
  auto tile_of = [&](mlir::Value value, int k_dim,
                     std::vector<mlir::Operation*>& ops,
                     mlir::Value& operand) -> xtile::ExtractTileOp {
    if (auto mask = value.getDefiningOp<mlir::scf::IfOp>()) {
      ++num_masked;
      xtile::ExtractTileOp extract = MatchMask(r, mask, k_dim, ops, operand);
      mask_failed |= !extract;
      return extract;
    }
    operand = value;
    return MatchOperandOps(r, operand, ops);
  };
  r.lhs = tile_of(dot.getLhs(), lhs_k, r.lhs_ops, r.lhs_operand);
  r.rhs = tile_of(dot.getRhs(), rhs_k, r.rhs_ops, r.rhs_operand);
  if (mask_failed) {
    return mlir::failure();
  }
  // Extracts and masks are accepted in the loop only, so with two extracts
  // and as many masks as operands that have one, these are all of them.
  if (!r.lhs || !r.rhs || r.lhs == r.rhs || extracts.size() != 2 ||
      !dot.getLhs().hasOneUse() || !dot.getRhs().hasOneUse() ||
      static_cast<int>(masks.size()) != num_masked || num_masked == 1) {
    return dot.emitOpError()
           << "must multiply two tiles that the loop reads with xtile.extract "
              "and uses for nothing else, both or neither masked along the "
              "contracted dimension, each as it is or after elementwise arith "
              "operations on it and on constants: "
           << kSupported;
  }
  r.masked_k = num_masked == 2;
  // What else is in the loop computes the operands, or is a constant.
  for (mlir::Operation* op : others) {
    mlir::Attribute constant;
    if (!llvm::is_contained(r.lhs_ops, op) &&
        !llvm::is_contained(r.rhs_ops, op) &&
        !(op->getNumResults() == 1 &&
          MatchSplatConstant(op->getResult(0), constant))) {
      return op->emitOpError() << "is not supported here: " << kSupported;
    }
  }

  llvm::ArrayRef<int64_t> lhs_shape = dot.getLhs().getType().getShape();
  llvm::ArrayRef<int64_t> rhs_shape = dot.getRhs().getType().getShape();
  r.tile_m = lhs_shape[r.a_dims[0]];
  r.tile_k = lhs_shape[r.a_dims[1]];
  r.tile_n = rhs_shape[r.b_dims[0]];
  const int64_t product_shape[] = {r.tile_m, r.tile_n};
  if (rhs_shape[r.b_dims[1]] != r.tile_k ||
      mlir::cast<mlir::RankedTensorType>(dot.getResult().getType())
              .getShape() != llvm::ArrayRef<int64_t>(product_shape)) {
    return dot.emitOpError() << "has operand and result shapes that are not "
                                "those of a matrix product";
  }

  std::optional<MmaRule> mma = ChooseF32MmaRule(rocm_cc);
  if (!mma.has_value()) {
    return dot.emitOpError()
           << "has no matrix instruction to use: the FlyDSL lowering has no "
              "rule for f32 products on "
           << rocm_cc.gfx_version();
  }
  if (r.tile_m % mma->tile_m() != 0 || r.tile_n % mma->tile_n() != 0 ||
      r.tile_k % mma->k != 0) {
    return dot.emitOpError()
           << "multiplies " << r.tile_m << "x" << r.tile_k << " by " << r.tile_k
           << "x" << r.tile_n
           << " tiles, but the matrix instructions of a block cover "
           << mma->tile_m() << "x" << mma->k << " by " << mma->k << "x"
           << mma->tile_n() << " at a time and the tiles must be a multiple "
           << "of that";
  }
  if (!SetF32Mfma(dot.getContext(), *mma)) {
    return dot.emitOpError() << "has a matrix instruction of which FlyDSL "
                                "does not say how many threads run it";
  }
  r.mma = *mma;
  return mlir::success();
}

// The values that `value` takes, or nothing if they are not known.
//
// `GetRange` computes the range of an `xla.apply_indexing` from the values
// that its map declares for the operands, and `xla-simplify-affine` lowers the
// op with the same assumption. Nothing verifies that the operands stay inside
// what the map declares, and a block or an iteration outside of it would
// address a tile that this range does not describe. So the range counts only
// if every operand does stay inside. Operands that the map does not compute
// with are exempt: XLA passes the tile id for the thread id `tid in [0, 0]`
// of maps that ignore it.
std::optional<Interval> GetProvenRange(mlir::Value value) {
  auto apply = value.getDefiningOp<ApplyIndexingOp>();
  if (!apply) {
    return GetRange(value);
  }
  const IndexingMap map = apply.getIndexingMap();
  const int64_t num_dims = map.GetDimensionCount();
  for (auto [index, operand] : llvm::enumerate(apply.getOperands())) {
    const int64_t i = index;
    const bool is_dim = i < num_dims;
    const bool is_used =
        is_dim ? map.GetSymbolicMap().IsFunctionOfDim(i)
               : map.GetSymbolicMap().IsFunctionOfSymbol(i - num_dims);
    if (!is_used) {
      continue;
    }
    const Interval& declared =
        is_dim ? map.GetDimensionBound(i) : map.GetSymbolBound(i - num_dims);
    std::optional<Interval> values = GetProvenRange(operand);
    if (!values.has_value() || !declared.Contains(*values)) {
      return std::nullopt;
    }
  }
  return GetRange(value);
}

// Whether `a` and `b` have the same value in every block: they are one value,
// or the results of two xla.apply_indexing that compute the same expression
// of the same operands. Expressions that use a symbol (the iteration of the
// loop) are not compared.
bool IsSameOffset(mlir::Value a, mlir::Value b) {
  if (a == b) {
    return true;
  }
  auto apply_a = a.getDefiningOp<ApplyIndexingOp>();
  auto apply_b = b.getDefiningOp<ApplyIndexingOp>();
  if (!apply_a || !apply_b) {
    return false;
  }
  const IndexingMap map_a = apply_a.getIndexingMap();
  const IndexingMap map_b = apply_b.getIndexingMap();
  const int64_t num_dims = map_a.GetDimensionCount();
  if (map_b.GetDimensionCount() != num_dims || map_a.GetNumResults() != 1 ||
      map_b.GetNumResults() != 1) {
    return false;
  }
  for (const IndexingMap* map : {&map_a, &map_b}) {
    for (int64_t i = 0; i < map->GetSymbolCount(); ++i) {
      if (map->GetSymbolicMap().IsFunctionOfSymbol(i)) {
        return false;
      }
    }
  }
  // A dimension has the same number in the expressions of both maps, so equal
  // expressions are the same function of the dimensions.
  if (map_a.GetSymbolicMap().GetResult(0) !=
      map_b.GetSymbolicMap().GetResult(0)) {
    return false;
  }
  for (int64_t i = 0; i < num_dims; ++i) {
    if (map_a.GetSymbolicMap().IsFunctionOfDim(i) &&
        apply_a.getOperand(i) != apply_b.getOperand(i)) {
      return false;
    }
  }
  return true;
}

// Checks that `op` reads or writes a whole tile that lies inside its buffer
// for every block and every iteration. XTile lets a tile reach past the end
// of its buffer and leaves it to the lowering to not touch that memory; this
// lowering copies whole tiles, so it needs a proof that it never happens.
//
// A dimension in `may_stick_out` is let off if the tile is not larger than
// the buffer: the kernel then moves a tile that would stick out back inside.
// `sticks_out` says for each dimension whether some tile would. A dimension
// in `masked` is let off too: it is MatchTail()'s to check.
mlir::LogicalResult MatchTile(GemmRecipe& r, xtile::TiledBufferInterface op,
                              std::array<bool, 2> may_stick_out,
                              std::array<bool, 2> masked,
                              std::array<bool, 2>& sticks_out) {
  mlir::Value buffer = op.getBuffer();
  if (!llvm::is_contained(r.entry.getInputOutputBuffers(), buffer)) {
    return op->emitOpError()
           << "must address a buffer of the kernel directly: " << kSupported;
  }

  llvm::ArrayRef<int64_t> tile = op.getFullTileShape();
  if (tile != op.getTile().getType().getShape() ||
      llvm::any_of(op.getStrides(),
                   [](int64_t stride) { return stride != 1; })) {
    return op->emitOpError()
           << "must address a contiguous 2-D tile; strides and dropped "
              "dimensions are not supported by the FlyDSL lowering";
  }

  mlir::MemRefType buffer_type = op.getBuffer().getType();
  for (int dim = 0; dim < 2; ++dim) {
    const int64_t size = buffer_type.getDimSize(dim);
    std::optional<Interval> offsets = GetProvenRange(op.getOffsets()[dim]);
    if (!offsets.has_value()) {
      return op->emitOpError()
             << "has an offset in dimension " << dim
             << " whose values are not known, so the tile cannot be shown to "
                "lie inside the buffer: an offset must be a constant or an "
                "xla.apply_indexing whose operands stay inside the domain of "
                "its map";
    }
    const bool inside = offsets->upper <= size - tile[dim];
    const bool can_move_back = may_stick_out[dim] && tile[dim] <= size;
    if (offsets->lower < 0 || (!inside && !can_move_back && !masked[dim])) {
      return op->emitOpError()
             << "may reach outside its buffer in dimension " << dim
             << ": a tile of " << tile[dim] << " at offsets [" << offsets->lower
             << ", " << offsets->upper << "] in a dimension of " << size
             << ". The FlyDSL lowering moves a tile back inside along M and "
                "along N, where the tile of the output has the offset of the "
                "operand's tile and the tile is not larger than the matrix, "
                "and leaves out what sticks out along the contracted "
                "dimension where the function masks it";
    }
    sticks_out[dim] = !inside && !masked[dim];
  }
  return mlir::success();
}

// Checks that `broadcast` repeats a tile of a vector along one dimension of
// the tile of C, of shape `tile_shape`, and returns that tile: a bias, one
// value for every column that is repeated along the rows, or the other way
// round. Returns nullopt after reporting why it is not.
//
// The tile of the vector has to start where the tile of C starts along the
// dimension that the two share: the same offset, in a dimension of the same
// size. It then lies inside its buffer wherever the tile of C does, which
// MatchTiles() checks, and where the kernel moves the tile of C back inside
// its matrix, the tile of the vector moves with it.
std::optional<TileOperand> MatchVectorOperand(
    GemmRecipe& r, mlir::stablehlo::BroadcastInDimOp broadcast,
    llvm::ArrayRef<int64_t> tile_shape) {
  auto fail = [&](std::string_view why) -> std::optional<TileOperand> {
    broadcast.emitOpError()
        << "does not repeat a tile of a vector along the rows or the "
           "columns of the tile that the function stores: "
        << std::string(why) << "; " << kSupported;
    return std::nullopt;
  };
  auto extract = broadcast.getOperand().getDefiningOp<xtile::ExtractTileOp>();
  llvm::ArrayRef<int64_t> dims = broadcast.getBroadcastDimensions();
  if (!extract || !extract.getResult().hasOneUse()) {
    return fail(
        "it does not repeat a tile that the function reads with "
        "xtile.extract and uses for nothing else");
  }
  auto result = mlir::dyn_cast<mlir::RankedTensorType>(broadcast.getType());
  if (!result || result.getShape() != tile_shape || tile_shape.size() != 2 ||
      dims.size() != 1 || dims[0] < 0 || dims[0] > 1) {
    return fail(
        "it does not make a tile of the shape of the stored tile "
        "from a vector");
  }
  const int along = static_cast<int>(dims[0]);
  auto tile = mlir::cast<xtile::TiledBufferInterface>(extract.getOperation());
  auto out = mlir::cast<xtile::TiledBufferInterface>(r.insert.getOperation());
  mlir::MemRefType buffer = tile.getBuffer().getType();
  if (!llvm::is_contained(r.entry.getInputOutputBuffers(), tile.getBuffer()) ||
      buffer.getRank() != 1 ||
      tile.getFullTileShape() != tile.getTile().getType().getShape() ||
      tile.getFullTileShape()[0] != tile_shape[along] ||
      tile.getStrides()[0] != 1) {
    return fail(
        "its tile is not a contiguous part of a 1-D buffer of the "
        "kernel, as long as the stored tile is along that dimension");
  }
  if (buffer.getDimSize(0) != out.getBuffer().getType().getDimSize(along) ||
      !IsSameOffset(tile.getOffsets()[0], out.getOffsets()[along])) {
    return fail(
        "its tile does not start where the stored tile starts "
        "along that dimension, in a dimension of the same size");
  }
  TileOperand operand;
  operand.extract = extract;
  (along == 0 ? operand.m_dim : operand.n_dim) = 0;
  return operand;
}

// Checks that the function stores the accumulator of the loop, or what its
// epilogue makes of it:
//
//   accumulator = scf.for ...
//   ...                      elementwise operations, see IsElementwise()
//   xtile.insert ...
//
// Every operation of the epilogue computes a value for each element of the
// tile from the accumulator, from the operations before it, from constants
// that repeat one value (see MatchSplatConstant()) and from tiles of
// vectors that are repeated along the other dimension (see
// MatchVectorOperand()). An element of the stored tile then depends on the
// same element of the accumulator and on nothing else of the tile, and on
// buffers that the kernel does not write. So a thread computes it from the
// element that it holds, see KernelEmitter::EmitEpilogue(), and a tile that
// is moved back inside its matrix stores what its neighbour stores, see
// MatchTiles().
mlir::LogicalResult MatchEpilogue(GemmRecipe& r) {
  mlir::Value accumulator = r.loop.getResult(0);
  llvm::ArrayRef<int64_t> tile_shape =
      mlir::cast<mlir::RankedTensorType>(accumulator.getType()).getShape();
  // The values that the epilogue has for every element of the tile, and
  // which of them are computed from the accumulator.
  llvm::DenseSet<mlir::Value> values = {accumulator};
  llvm::DenseSet<mlir::Value> of_accumulator = {accumulator};
  auto is_value = [&](mlir::Value value) {
    mlir::Attribute constant;
    auto type = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
    return values.contains(value) || (type && type.getShape() == tile_shape &&
                                      MatchSplatConstant(value, constant));
  };
  for (mlir::Operation* op : r.epilogue) {
    // The broadcast of a constant, and the tile of a buffer: checked where
    // they are used.
    mlir::Attribute constant;
    if ((op->getNumResults() == 1 &&
         MatchSplatConstant(op->getResult(0), constant)) ||
        mlir::isa<xtile::ExtractTileOp>(op)) {
      continue;
    }
    if (auto broadcast =
            mlir::dyn_cast<mlir::stablehlo::BroadcastInDimOp>(op)) {
      std::optional<TileOperand> operand =
          MatchVectorOperand(r, broadcast, tile_shape);
      if (!operand.has_value()) {
        return mlir::failure();
      }
      r.operands[broadcast.getResult()] = *operand;
      values.insert(broadcast.getResult());
      continue;
    }
    if (!IsElementwise(*op)) {
      return op->emitOpError() << "is not supported here: " << kSupported;
    }
    if (!llvm::all_of(op->getOperands(), is_value)) {
      return op->emitOpError()
             << "must compute its tile from the accumulator of the loop, "
                "from the operations after the loop, from constants that "
                "repeat one value and from vectors that are repeated along "
                "the rows or the columns: "
             << kSupported;
    }
    const bool uses_accumulator = llvm::any_of(
        op->getOperands(),
        [&](mlir::Value operand) { return of_accumulator.contains(operand); });
    for (mlir::Value result : op->getResults()) {
      values.insert(result);
      if (uses_accumulator) {
        of_accumulator.insert(result);
      }
    }
  }
  mlir::Value stored = r.insert.getSource();
  if (!of_accumulator.contains(stored) ||
      !mlir::cast<mlir::RankedTensorType>(stored.getType())
           .getElementType()
           .isF32()) {
    return r.insert.emitOpError()
           << "must store the accumulator of the loop, or what elementwise "
              "operations make of it: "
           << kSupported;
  }
  return mlir::success();
}

// Checks the tiles of the operands and of the output, see MatchTile().
//
// A tile along M or along N may stick out: the kernel moves it back so that
// it ends where the matrix ends, and computes a part of its neighbour's
// elements again. That is the product only if the tile of the operand and
// the tile of the output move by the same amount, so the two need the same
// offset in dimensions of the same size. Along K a tile that is moved back
// would add a part of the sum twice: there every tile has to fit, unless the
// function masks what sticks out, see MatchTail().
mlir::LogicalResult MatchTiles(GemmRecipe& r) {
  auto lhs = mlir::cast<xtile::TiledBufferInterface>(r.lhs.getOperation());
  auto rhs = mlir::cast<xtile::TiledBufferInterface>(r.rhs.getOperation());
  auto out = mlir::cast<xtile::TiledBufferInterface>(r.insert.getOperation());
  auto shared = [&](xtile::TiledBufferInterface operand, int operand_dim,
                    int out_dim) {
    return operand.getBuffer().getType().getDimSize(operand_dim) ==
               out.getBuffer().getType().getDimSize(out_dim) &&
           IsSameOffset(operand.getOffsets()[operand_dim],
                        out.getOffsets()[out_dim]);
  };
  const bool m_shared = shared(lhs, r.a_dims[0], 0);
  const bool n_shared = shared(rhs, r.b_dims[0], 1);
  std::array<bool, 2> lhs_may = {false, false};
  std::array<bool, 2> rhs_may = {false, false};
  lhs_may[r.a_dims[0]] = m_shared;
  rhs_may[r.b_dims[0]] = n_shared;
  std::array<bool, 2> lhs_masked = {false, false};
  std::array<bool, 2> rhs_masked = {false, false};
  lhs_masked[r.a_dims[1]] = r.masked_k;
  rhs_masked[r.b_dims[1]] = r.masked_k;
  std::array<bool, 2> lhs_out = {false, false};
  std::array<bool, 2> rhs_out = {false, false};
  std::array<bool, 2> out_out = {false, false};
  if (mlir::failed(MatchTile(r, lhs, lhs_may, lhs_masked, lhs_out)) ||
      mlir::failed(MatchTile(r, rhs, rhs_may, rhs_masked, rhs_out)) ||
      mlir::failed(MatchTile(r, out, {m_shared, n_shared}, {false, false},
                             out_out))) {
    return mlir::failure();
  }
  r.shift_m = lhs_out[r.a_dims[0]] || out_out[0];
  r.shift_n = rhs_out[r.b_dims[0]] || out_out[1];
  return mlir::success();
}

// Whether the tile that `op` reads in step i of the loop starts at
// i * `tile_size` in dimension `dim` of its buffer, for each of the `count`
// steps of a loop that counts from 0 in steps of 1.
bool StartsAtMultiples(GemmRecipe& r, xtile::TiledBufferInterface op,
                       int dim, int64_t tile_size, int64_t count) {
  mlir::Value offset = op.getOffsets()[dim];
  llvm::APInt constant;
  if (mlir::matchPattern(offset, mlir::m_ConstantInt(&constant))) {
    return count <= 1 && constant.isZero();
  }
  auto apply = offset.getDefiningOp<ApplyIndexingOp>();
  if (!apply) {
    return false;
  }
  const IndexingMap map = apply.getIndexingMap();
  const SymbolicMap& symbolic = map.GetSymbolicMap();
  if (map.GetNumResults() != 1) {
    return false;
  }
  // The offset may depend on the step only, which is a symbol of the map.
  const int64_t num_dims = map.GetDimensionCount();
  for (int64_t i = 0; i < num_dims; ++i) {
    if (symbolic.IsFunctionOfDim(i)) {
      return false;
    }
  }
  std::optional<int64_t> step;
  for (int64_t i = 0; i < map.GetSymbolCount(); ++i) {
    if (!symbolic.IsFunctionOfSymbol(i)) {
      continue;
    }
    if (step.has_value() ||
        apply.getOperand(num_dims + i) != r.loop.getInductionVar()) {
      return false;
    }
    step = i;
  }
  std::vector<int64_t> dims(num_dims, 0);
  std::vector<int64_t> symbols(map.GetSymbolCount(), 0);
  for (int64_t i = 0; i < count; ++i) {
    if (step.has_value()) {
      symbols[*step] = i;
    }
    if (symbolic.Evaluate(dims, symbols)[0] != i * tile_size) {
      return false;
    }
  }
  return true;
}

// Finds the tail of a function that masks its tiles along K: what is left of
// K after the last whole tile along it. XTile's loop has one step more for
// it, in which the tiles stick out of A and of B and the masks zero what
// sticks out. The kernel runs the steps of the whole tiles in its loop and
// then multiplies the tail, of which it reads only what exists, see
// KernelEmitter::EmitTail().
//
// That is the function's product only if the masks are about the elements
// that stick out. MatchMask() has checked that a mask keeps element j of the
// tile of step i if i * tile_k + j is before the end of K, so what is left
// to check is that the tile of step i does start at i * tile_k.
mlir::LogicalResult MatchTail(GemmRecipe& r) {
  if (!r.masked_k) {
    return mlir::success();
  }
  auto lhs = mlir::cast<xtile::TiledBufferInterface>(r.lhs.getOperation());
  auto rhs = mlir::cast<xtile::TiledBufferInterface>(r.rhs.getOperation());
  const int64_t size = lhs.getBuffer().getType().getDimSize(r.a_dims[1]);
  if (!r.steps.has_value() || r.steps->first != 0 || r.steps->stride != 1 ||
      rhs.getBuffer().getType().getDimSize(r.b_dims[1]) != size ||
      !StartsAtMultiples(r, lhs, r.a_dims[1], r.tile_k, r.steps->count) ||
      !StartsAtMultiples(r, rhs, r.b_dims[1], r.tile_k, r.steps->count)) {
    return r.loop.emitOpError()
           << "masks its tiles along the contracted dimension, which the "
              "FlyDSL lowering supports only for a loop that counts the "
              "tiles from 0 and reads tile i of both operands at i times "
              "the tile size, in contracted dimensions of one size";
  }
  const int64_t whole_tiles = size / r.tile_k;
  const int64_t left = size - whole_tiles * r.tile_k;
  if (r.steps->count > whole_tiles + (left > 0 ? 1 : 0)) {
    return r.loop.emitOpError()
           << "has " << r.steps->count << " steps of " << r.tile_k
           << " along a contracted dimension of " << size
           << ": a tile that lies outside of it altogether is not supported "
              "by the FlyDSL lowering";
  }
  if (r.steps->count <= whole_tiles) {
    return mlir::success();
  }
  // A matrix instruction of which only a part along K exists has the threads
  // that hold the rest load nothing, see KernelEmitter::EmitTailStep(). A
  // thread is one or the other only if it holds one place along K, that is,
  // if the M x K and the N x K that the instruction takes are one value for
  // each thread of the wave.
  const MmaRule& mma = r.mma;
  if (left % mma.k != 0 &&
      (mma.m * mma.k != mma.wave_size || mma.n * mma.k != mma.wave_size)) {
    return r.dot.emitOpError()
           << "leaves " << left << " of the contracted dimension after the "
           << "last whole tile, which is not a multiple of the " << mma.k
           << " that a matrix instruction takes; the FlyDSL lowering "
              "supports that only with an instruction of which a thread "
              "holds one value of each operand";
  }
  r.tail_k = left;
  r.steps->count = whole_tiles;
  return mlir::success();
}

// Decides which operands of `r` the kernel stages for its load path, or
// reports why the product cannot take that load path.
//
// With a load path through shared memory, the kernel stages every operand
// whose K is contiguous in memory and that can be staged, A first, as long as
// the shared memory of a block holds them. A product of which nothing can be
// staged is refused: its kernel would be the one of the direct load path.
mlir::LogicalResult MatchStaging(GemmRecipe& r) {
  if (r.load_path == LoadPath::kDirect) {
    return mlir::success();
  }
  // A staged tile is fetched two steps before it is multiplied, which takes
  // the number of steps.
  if (!r.steps.has_value() || r.steps->count == 0) {
    return r.loop.emitOpError()
           << "must have constant bounds and at least one whole tile along "
              "the contracted dimension for a load path through shared memory";
  }
  if (!r.shared_memory_bytes.has_value()) {
    return r.dot.emitOpError()
           << "cannot take a load path through shared memory: the target "
              "does not say how much shared memory a block has";
  }
  int64_t available_bytes = *r.shared_memory_bytes;
  if (r.a_dims[1] == 1) {
    if (std::optional<StagingPlan> plan = PlanStagingOfA(r);
        plan.has_value() && plan->bytes <= available_bytes) {
      r.stage_a = true;
      available_bytes -= plan->bytes;
    }
  }
  if (r.b_dims[1] == 1) {
    if (std::optional<StagingPlan> plan = PlanStagingOfB(r);
        plan.has_value() && plan->bytes <= available_bytes) {
      r.stage_b = true;
      available_bytes -= plan->bytes;
    }
  }
  if (!r.stage_a && !r.stage_b) {
    return r.dot.emitOpError()
           << "has no operand that can go through shared memory: one whose K "
              "is contiguous in memory, whose rows of K a wave of "
           << r.mma.wave_size << " threads fetches whole, "
           << kWidestCopyBits
           << " bits per thread at a time, and whose tiles take at most the "
           << *r.shared_memory_bytes
           << " bytes of shared memory that a block has for the waves of a "
              "block";
  }
  return mlir::success();
}

// Fills in `r`, whose entry function and load path are set, or reports why
// the function is not a matrix product that the lowering supports with that
// load path.
mlir::LogicalResult MatchGemmRecipe(GemmRecipe& r,
                                    const se::RocmComputeCapability& rocm_cc) {
  std::vector<xtile::ExtractTileOp> extracts;
  std::vector<mlir::scf::IfOp> masks;
  std::vector<mlir::Operation*> others;
  if (mlir::failed(MatchEntry(r)) ||
      mlir::failed(CollectOps(r, extracts, masks, others)) ||
      mlir::failed(MatchAccumulation(r)) || mlir::failed(MatchEpilogue(r)) ||
      mlir::failed(MatchDot(r, extracts, masks, others, rocm_cc)) ||
      mlir::failed(MatchTiles(r))) {
    return mlir::failure();
  }
  r.steps = CountSteps(r.loop);
  if (mlir::failed(MatchTail(r))) {
    return mlir::failure();
  }
  const int64_t insert_shape[] = {r.tile_m, r.tile_n};
  if (r.insert.getFullTileShape() != llvm::ArrayRef<int64_t>(insert_shape)) {
    return r.insert.emitOpError()
           << "must store a tile of the shape of the product";
  }
  return MatchStaging(r);
}

// A range of a tile: along dimension i of the tile, `size[i]` elements from
// element `first[i]` on. A size of kWhole is the size of the tile.
constexpr int64_t kWhole = -1;
struct Range {
  std::array<int64_t, 2> first = {0, 0};
  std::array<int64_t, 2> size = {kWhole, kWhole};
};

// A range of a tile along K, the second dimension of a tile of A and of B.
struct RangeOfK {
  int64_t first = 0;
  int64_t size = kWhole;
};

// Writes the Fly IR kernel of a recipe.
class KernelEmitter {
 public:
  KernelEmitter(const GemmRecipe& recipe, mlir::gpu::GPUModuleOp gpu_module)
      : r_(recipe),
        context_(gpu_module.getContext()),
        loc_(r_.entry.getLoc()),
        b_(context_) {
    b_.setInsertionPointToEnd(&gpu_module.getBodyRegion().front());
  }

  void Emit() {
    xtile::EntryFuncOp entry = r_.entry;
    const MmaRule& mma = r_.mma;

    // The kernel takes one pointer per buffer, in the order of the entry
    // function, and says how it has to be launched.
    mlir::Type pointer = fly::PointerType::get(
        b_.getF32Type(),
        fly::AddressSpaceAttr::get(context_, fly::AddressSpace::Global));
    llvm::SmallVector<mlir::Type> arg_types(
        entry.getInputOutputBuffers().size(), pointer);
    mlir::gpu::GPUFuncOp kernel = mlir::gpu::GPUFuncOp::create(
        b_, loc_, entry.getSymName(), b_.getFunctionType(arg_types, {}));
    kernel.setKernel(true);
    const int32_t block_size[] = {static_cast<int32_t>(mma.threads()), 1, 1};
    const int32_t grid_size[] = {static_cast<int32_t>(r_.num_blocks), 1, 1};
    kernel.setKnownBlockSize(llvm::ArrayRef<int32_t>(block_size));
    kernel.setKnownGridSize(llvm::ArrayRef<int32_t>(grid_size));
    b_.setInsertionPointToStart(&kernel.getBody().front());
    for (const auto& [index, buffer] :
         llvm::enumerate(entry.getInputOutputBuffers())) {
      mlir::Value source = buffer;
      mlir::Value argument = kernel.getArgument(index);
      mapping_.map(source, argument);
    }

    // One block computes one tile, so the block is XTile's tile id.
    mlir::Value tile_id = entry.getProgramId();
    mlir::Value block =
        mlir::gpu::BlockIdOp::create(b_, loc_, mlir::gpu::Dimension::x);
    mapping_.map(tile_id, block);
    mlir::Value thread_id =
        mlir::gpu::ThreadIdOp::create(b_, loc_, mlir::gpu::Dimension::x);
    thread_number_ =
        mlir::arith::IndexCastOp::create(b_, loc_, b_.getI32Type(), thread_id);
    thread_ = fly::MakeIntTupleOp::create(
        b_, loc_,
        fly::IntTupleType::get(fly::IntTupleAttr::getLeafDynamic(context_)),
        mlir::ValueRange{thread_number_});

    // The instruction, repeated over the waves of the block: instruction
    // (i, j) of the `repeat_m` x `repeat_n` runs on wave i + repeat_m * j.
    // Which thread holds which element of a tile follows from this value.
    mma_atom_ = fly::MakeMmaAtomOp::create(
        b_, loc_, fly::MmaAtomType::get(mma.instruction));

    // A wave runs `tile_k / mma.k` instructions on a tile, one after the other
    // along K, and a thread holds one value of A and one of B for each. The
    // instructions are taken `k_group` at a time, and the K of a group is
    // renumbered so that the values that a thread holds for the group are
    // next to each other along K: instruction j of the group takes
    // K = j, k_group + j, 2 * k_group + j, ... of the group in place of
    // K = mma.k * j, mma.k * j + 1, ... A product does not depend on the
    // order of K as long as A and B agree on it, and one load instruction
    // can then fetch a thread's values of a whole group where K is
    // contiguous in memory.
    // A group is as many values as one load instruction moves, or the largest
    // power of two below that of which the instructions are a multiple.
    const int64_t at_once = MaxValuesAtOnce(b_.getF32Type());
    const int64_t k_steps = r_.tile_k / mma.k;
    const int64_t k_group = LargestGroup(k_steps, at_once);

    // The same along N, for a B whose N is contiguous in its buffer. A wave
    // runs `tile_n / mma.tile_n()` instructions side by side along N, and a
    // thread holds one value of B for each. They are taken `n_group` at a
    // time, and the N of a group is renumbered so that a thread's values are
    // next to each other: the thread that holds column c of the instruction
    // of wave w holds N = n_group * c + mma.n * n_group * w + j for
    // instruction j of the group, in place of N = c + mma.n * w +
    // mma.tile_n() * j. The tile of C is numbered the same way, so every
    // element of the product still lands where it belongs.
    //
    // A group takes a power of two of instructions (with f32, 4 or 2), which
    // a wave only has if their number is a multiple of that. So the tile is
    // cut along N into parts: as much of it as the largest groups cover, then
    // what the next smaller groups cover, down to a single instruction. A
    // tile of 160 along N, 5 instructions per wave, is a part of 128 and one
    // of 32. Each part has its own arrangement of matrix instructions, and
    // with it its own registers of B and of C; all parts multiply the same
    // registers of A. A tile of 32, 64, 128 or 256 along N is one part.
    const int64_t columns = r_.tile_n / mma.tile_n();
    if (r_.b_dims[0] != 1) {
      parts_.push_back({.first = 0, .size = r_.tile_n, .n_group = 1});
    } else {
      int64_t first = 0;
      for (int64_t n_group = at_once; n_group >= 1; n_group /= 2) {
        const int64_t part_columns = (columns - first) / n_group * n_group;
        if (part_columns > 0) {
          parts_.push_back({.first = first * mma.tile_n(),
                            .size = part_columns * mma.tile_n(),
                            .n_group = n_group});
          first += part_columns;
        }
      }
    }
    for (Part& part : parts_) {
      part.tiled_mma = EmitTiledMma(part.n_group, k_group);
    }
    auto tiled_of = [](const Part& part) { return TiledOf(part.tiled_mma); };

    auto lhs = mlir::cast<xtile::TiledBufferInterface>(r_.lhs.getOperation());
    auto rhs = mlir::cast<xtile::TiledBufferInterface>(r_.rhs.getOperation());
    auto out =
        mlir::cast<xtile::TiledBufferInterface>(r_.insert.getOperation());

    // Copies arranged so that each thread moves exactly the elements that the
    // instruction wants it to hold: one f32 at a time, or the values of a
    // group at once: the `k_group` values along K for an operand whose K is
    // contiguous in its buffer, the `n_group` values along N of a part for a
    // B whose N is. `n_group` is 1 for a B whose K is contiguous.
    //
    // A and B are read through buffer descriptors where they can be, see
    // EmitBufferDescriptor(). A staged operand reaches the registers of the
    // instruction from shared memory instead, see EmitStaging().
    descriptor_a_ = EmitBufferDescriptor(lhs);
    descriptor_b_ = EmitBufferDescriptor(rhs);
    if (r_.stage_a || r_.stage_b) {
      auto index = [&](int64_t value) -> mlir::Value {
        return mlir::arith::ConstantIndexOp::create(b_, loc_, value);
      };
      mlir::Value wave = mlir::arith::DivUIOp::create(b_, loc_, thread_id,
                                                      index(mma.wave_size));
      lane_ = IntTuple(mlir::arith::RemUIOp::create(b_, loc_, thread_id,
                                                    index(mma.wave_size)),
                       32);
      // Wave i + repeat_m * j runs instruction (i, j).
      mlir::Value wave_m =
          mlir::arith::RemUIOp::create(b_, loc_, wave, index(mma.repeat_m));
      mlir::Value wave_n =
          mlir::arith::DivUIOp::create(b_, loc_, wave, index(mma.repeat_m));
      if (r_.stage_a) {
        staged_a_ =
            EmitStaging(lhs, r_.a_dims, descriptor_a_, mma.m, mma.repeat_m,
                        mma.repeat_n, wave_m, wave_n, *PlanStagingOfA(r_));
      }
      if (r_.stage_b) {
        staged_b_ =
            EmitStaging(rhs, r_.b_dims, descriptor_b_, mma.n, mma.repeat_n,
                        mma.repeat_m, wave_n, wave_m, *PlanStagingOfB(r_));
      }
    }
    copy_atom_ = EmitCopyAtom(1);
    copy_atom_a_ =
        EmitCopyAtom(r_.a_dims[1] == 1 ? k_group : 1,
                     descriptor_a_ != nullptr && !staged_a_.has_value());
    for (Part& part : parts_) {
      part.copy_atom_b =
          EmitCopyAtom(r_.b_dims[1] == 1 ? k_group : part.n_group,
                       descriptor_b_ != nullptr && !staged_b_.has_value());
    }
    // The registers of A are the same in every part: the parts differ in the
    // order along N only.
    copy_a_ = EmitTiledCopy(copy_atom_a_,
                            Layout(tiled_of(parts_[0]).get_layoutA_TV()),
                            mma.tile_m(), mma.k * k_group);
    for (Part& part : parts_) {
      part.copy_b = EmitTiledCopy(part.copy_atom_b,
                                  Layout(tiled_of(part).get_layoutB_TV()),
                                  mma.tile_n() * part.n_group, mma.k * k_group);
    }
    for (Part& part : parts_) {
      part.copy_c =
          EmitTiledCopy(copy_atom_, Layout(tiled_of(part).get_layoutC_TV()),
                        mma.tile_m(), mma.tile_n() * part.n_group);
    }

    // Registers for this thread's share of a tile of A, B and C. Only the
    // shape of the tile matters for them, so the tile at the start of the
    // buffer stands in for all tiles. A and B have two sets, which take
    // turns: one holds the tile that is being multiplied, the other the tile
    // that is loaded ahead for the step after it (see EmitLoop()).
    for (int set = 0; set < 2; ++set) {
      a_sets_[set] = EmitRegisters(fly::MmaOperand::A, parts_[0].tiled_mma,
                                   FirstTile(lhs, r_.a_dims));
      for (Part& part : parts_) {
        part.b_sets[set] =
            EmitRegisters(fly::MmaOperand::B, part.tiled_mma,
                          FirstTile(rhs, r_.b_dims, RangeOfB(part)));
      }
    }
    for (Part& part : parts_) {
      part.c_regs = EmitRegisters(fly::MmaOperand::C, part.tiled_mma,
                                  FirstTile(out, {0, 1}, RangeOfC(part)));
    }

    // The instructions of a thread in one step of the loop.
    {
      const int64_t pieces_m = r_.tile_m / mma.tile_m();
      const int64_t pieces_n = r_.tile_n / mma.tile_n();
      const int64_t groups_k = k_steps / k_group;
      counts_.mmas = pieces_m * pieces_n * k_steps;
      if (staged_a_.has_value()) {
        counts_.fetches += PlanStagingOfA(r_)->fetches;
        counts_.reads += pieces_m * groups_k;
      } else {
        counts_.loads += pieces_m * (r_.a_dims[1] == 1 ? groups_k : k_steps);
      }
      if (staged_b_.has_value()) {
        counts_.fetches += PlanStagingOfB(r_)->fetches;
        counts_.reads += pieces_n * groups_k;
      } else if (r_.b_dims[1] == 1) {
        counts_.loads += pieces_n * groups_k;
      } else {
        for (const Part& part : parts_) {
          counts_.loads += part.size / mma.tile_n() / part.n_group * k_steps;
        }
      }
    }

    // The accumulator starts at the constant of the loop.
    for (const Part& part : parts_) {
      mlir::VectorType accumulator_type = mlir::VectorType::get(
          {r_.tile_m * part.size / mma.threads()}, b_.getF32Type());
      fly::MemRefStoreVecOp::create(
          b_, loc_,
          mlir::arith::ConstantOp::create(
              b_, loc_,
              mlir::DenseElementsAttr::get(accumulator_type, r_.init)),
          part.c_regs);
    }

    // The body, in the order of the entry function.
    for (mlir::Operation& op : entry.getBody().front()) {
      if (IsIndexComputation(op)) {
        b_.clone(op, mapping_);
      } else if (&op == r_.loop.getOperation()) {
        EmitLoop();
        EmitTail();
      } else if (&op == r_.insert.getOperation()) {
        // Store the tile of C: what the epilogue makes of the accumulator.
        for (const Part& part : parts_) {
          EmitEpilogue(part);
          mlir::Value tile = EmitTile(out, {0, 1}, RangeOfC(part));
          mlir::Value from = fly::TiledCopyRetileOp::create(
              b_, loc_, part.copy_c, part.c_regs);
          mlir::Value to = fly::TiledCopyPartitionDstOp::create(
              b_, loc_, part.copy_c, tile, thread_);
          fly::CopyOp::create(b_, loc_, copy_atom_, from, to, mlir::Value());
        }
        // Without an epilogue the compiler finds an order for the stores
        // itself, unless the kernel gives it another order for the last
        // multiplication (EmitOperandsFirst()): then it issues most stores
        // at the end.
        if (r_.insert.getSource() != r_.loop.getResult(0) ||
            !r_.lhs_ops.empty() || !r_.rhs_ops.empty()) {
          EmitStoreInterleaving();
        }
      } else if (mlir::isa<xtile::EntryFuncReturnOp>(op)) {
        mlir::gpu::ReturnOp::create(b_, loc_);
      }
    }
  }

 private:
  // A part of the tile along N whose matrix instructions take their values
  // of B `n_group` at a time, see Emit().
  struct Part {
    // Where the part starts in the tile along N, and its size.
    int64_t first = 0;
    int64_t size = 0;
    int64_t n_group = 1;
    // The matrix instructions of the part over the waves of the block.
    mlir::Value tiled_mma;
    // The copies that the loads of B and the store of C are made of.
    mlir::Value copy_atom_b;
    mlir::Value copy_b;
    mlir::Value copy_c;
    // This thread's share of the part of a tile of B, in two sets of
    // registers that take turns (see EmitLoop()), and of the accumulator.
    std::array<mlir::Value, 2> b_sets;
    mlir::Value c_regs;
  };

  // The range that `part` is of a tile of B, which is N x K, and of C; with
  // `k`, that range along K of B.
  static Range RangeOfB(const Part& part, RangeOfK k = {}) {
    return {.first = {part.first, k.first}, .size = {part.size, k.size}};
  }
  static Range RangeOfC(const Part& part) {
    return {.first = {0, part.first}, .size = {kWhole, part.size}};
  }
  // The range `k` of a tile of A, which is M x K.
  static Range RangeOfA(RangeOfK k) {
    return {.first = {0, k.first}, .size = {kWhole, k.size}};
  }

  // Applies the epilogue to this thread's share of `part` of the accumulator,
  // in the registers of the accumulator: after it they hold the thread's
  // share of the tile that the function stores.
  //
  // An operation of the epilogue is elementwise (see MatchEpilogue()), so the
  // kernel runs the same operation on the values that the thread holds, as
  // one vector, and a constant that repeats one value is a vector of it.
  // Which elements of the tile the thread holds does not come into it. It
  // does for a tile that the epilogue reads from a buffer, which the thread
  // loads the way it stores the tile of C, see EmitTileOperand().
  void EmitEpilogue(const Part& part) {
    mlir::Value accumulator = r_.loop.getResult(0);
    mlir::Value stored = r_.insert.getSource();
    if (stored == accumulator) {
      return;
    }
    // From the tiles of the function to this thread's values of them.
    mlir::IRMapping values;
    values.map(accumulator,
               fly::MemRefLoadVecOp::create(b_, loc_, part.c_regs));
    for (mlir::Operation* op : r_.epilogue) {
      for (mlir::Value tile : op->getResults()) {
        if (auto operand = r_.operands.find(tile);
            operand != r_.operands.end()) {
          values.map(tile, EmitTileOperand(operand->second, part));
        }
      }
    }
    fly::MemRefStoreVecOp::create(
        b_, loc_,
        EmitOnValues(r_.epilogue, SizeOf(part.c_regs), values, stored),
        part.c_regs);
  }

  // Runs the elementwise operations among `ops` (see IsElementwise()), which
  // the function runs on tiles, on the `size` values that this thread holds
  // of every tile, as vectors, and returns this thread's values of `result`.
  // `values` has the thread's values of the tiles that are not computed by
  // the operations. Every other tile is a constant that repeats one value,
  // which is a vector of that value.
  mlir::Value EmitOnValues(llvm::ArrayRef<mlir::Operation*> ops, int64_t size,
                           mlir::IRMapping& values, mlir::Value result) {
    auto vector_of = [&](mlir::Type tile) {
      return mlir::VectorType::get(
          {size}, mlir::cast<mlir::RankedTensorType>(tile).getElementType());
    };
    auto value_of = [&](mlir::Value tile) -> mlir::Value {
      if (mlir::Value value = values.lookupOrNull(tile)) {
        return value;
      }
      mlir::Attribute constant;
      const bool is_constant = MatchSplatConstant(tile, constant);
      (void)is_constant;
      assert(is_constant && "the recipe takes no other tile");
      mlir::Value value = mlir::arith::ConstantOp::create(
          b_, loc_,
          mlir::DenseElementsAttr::get(vector_of(tile.getType()), constant));
      values.map(tile, value);
      return value;
    };
    for (mlir::Operation* op : ops) {
      if (!IsElementwise(*op)) {
        continue;
      }
      mlir::OperationState state(op->getLoc(), op->getName());
      for (mlir::Value operand : op->getOperands()) {
        state.addOperands(value_of(operand));
      }
      state.addAttributes(op->getAttrs());
      for (mlir::Type type : op->getResultTypes()) {
        state.addTypes(vector_of(type));
      }
      mlir::Operation* on_values = b_.create(state);
      for (auto [tile, value] :
           llvm::zip(op->getResults(), on_values->getResults())) {
        values.map(tile, value);
      }
    }
    return value_of(result);
  }

  // Makes of the tile that `registers` hold this thread's share of the
  // operand of the product: runs the operations that the function has
  // between the xtile.extract `extract` and the product (`ops`, whose result
  // is `operand`, see MatchOperandOps()) on the values in the registers,
  // which then hold the result.
  //
  // `exists` is for the tail, and says whether this thread's share lies in
  // the part of the tile that exists. The function has zeros for the rest
  // after its operations, whatever they make of a zero, so the kernel puts
  // them back.
  void EmitOperandOps(xtile::ExtractTileOp extract,
                      llvm::ArrayRef<mlir::Operation*> ops, mlir::Value operand,
                      mlir::Value registers, mlir::Value exists = nullptr) {
    if (ops.empty()) {
      return;
    }
    const int64_t size = SizeOf(registers);
    mlir::IRMapping values;
    values.map(extract.getResult(),
               fly::MemRefLoadVecOp::create(b_, loc_, registers));
    mlir::Value result = EmitOnValues(ops, size, values, operand);
    if (exists != nullptr) {
      result = mlir::arith::SelectOp::create(
          b_, loc_, exists, result,
          mlir::arith::ConstantOp::create(b_, loc_,
                                          b_.getZeroAttr(result.getType())));
    }
    fly::MemRefStoreVecOp::create(b_, loc_, result, registers);
  }

  // Loads this thread's share of `part` of a tile that the epilogue reads
  // from a buffer, and returns it as a vector: its values are, in their
  // order, for the elements of the tile of C that the values of the
  // accumulator's registers are for.
  //
  // The tile is described to FlyDSL as a matrix of the shape of the part of
  // the tile of C: how far apart its elements are in the buffer along M and
  // along N, 0 for a dimension that the buffer has not, so that every
  // element along it is the same one. The thread then loads it with the copy
  // that it stores the tile of C with, into registers laid out like the ones
  // of the accumulator. Which element of the buffer goes with which value of
  // the accumulator is FlyDSL's to work out, as for the store.
  // (`operand` by value: the accessors of MLIR's op handles are not const.)
  mlir::Value EmitTileOperand(TileOperand operand, const Part& part) {
    auto tile =
        mlir::cast<xtile::TiledBufferInterface>(operand.extract.getOperation());
    mlir::Location loc = tile->getLoc();
    mlir::MemRefType buffer = tile.getBuffer().getType();
    // The buffer is row-major: how far apart neighbours along each of its
    // dimensions are.
    std::vector<int64_t> strides(buffer.getRank(), 1);
    for (int dim = static_cast<int>(buffer.getRank()) - 2; dim >= 0; --dim) {
      strides[dim] = strides[dim + 1] * buffer.getDimSize(dim + 1);
    }
    auto index = [&](int64_t value) -> mlir::Value {
      return mlir::arith::ConstantIndexOp::create(b_, loc, value);
    };
    // Where the part of the tile starts in the buffer, in elements.
    mlir::Value start =
        index(operand.n_dim >= 0 ? part.first * strides[operand.n_dim] : 0);
    for (int dim = 0; dim < buffer.getRank(); ++dim) {
      mlir::Value offset =
          EmitOffset(tile, dim, dim == operand.m_dim, dim == operand.n_dim);
      start = mlir::arith::AddIOp::create(
          b_, loc, start,
          mlir::arith::MulIOp::create(b_, loc, offset, index(strides[dim])));
    }
    mlir::Value first =
        fly::AddOffsetOp::create(b_, loc, Buffer(tile), IntTuple(start, 64));
    mlir::Value view = fly::MakeViewOp::create(
        b_, loc, first,
        Static(fly::LayoutType::get(
            Ints({r_.tile_m, part.size}),
            Ints({operand.m_dim >= 0 ? strides[operand.m_dim] : 0,
                  operand.n_dim >= 0 ? strides[operand.n_dim] : 0}))));
    mlir::Value registers =
        EmitRegisters(fly::MmaOperand::C, part.tiled_mma, view);
    EmitLoadOfTile(copy_atom_, part.copy_c, view, registers);
    return fly::MemRefLoadVecOp::create(b_, loc_, registers);
  }

  // The matrix instruction over the waves of the block, with the values that
  // a thread holds taken `n_group` at a time along N and `k_group` at a time
  // along K, see Emit().
  mlir::Value EmitTiledMma(int64_t n_group, int64_t k_group) {
    const MmaRule& mma = r_.mma;
    mlir::Value order;
    if (k_group > 1 || n_group > 1) {
      const mlir::Attribute keep = fly::LeafAttr::getNone(context_);
      const mlir::Attribute n_order =
          fly::LayoutAttr::get(Ints({mma.n, mma.repeat_n, n_group}),
                               Ints({n_group, mma.n * n_group, 1}));
      const mlir::Attribute k_order =
          fly::LayoutAttr::get(Ints({mma.k, k_group}), Ints({k_group, 1}));
      const mlir::Attribute modes[] = {keep, n_group > 1 ? n_order : keep,
                                       k_group > 1 ? k_order : keep};
      order = Static(fly::TileType::get(
          fly::TileAttr::get(context_, mlir::ArrayAttr::get(context_, modes))));
    }
    return fly::MakeTiledMmaOp::create(
        b_, loc_, mma_atom_,
        Static(fly::LayoutType::get(Ints({mma.repeat_m, mma.repeat_n, 1}),
                                    Ints({1, mma.repeat_m, 0}))),
        order);
  }

  static decltype(std::declval<fly::TiledMmaType>().getRef()) TiledOf(
      mlir::Value tiled_mma) {
    return mlir::cast<fly::TiledMmaType>(tiled_mma.getType()).getRef();
  }

  // Registers for this thread's share of a tile of the shape of `tile`, as
  // operand `operand` of `tiled_mma`.
  mlir::Value EmitRegisters(fly::MmaOperand operand, mlir::Value tiled_mma,
                            mlir::Value tile) {
    return fly::MmaMakeFragmentOp::create(b_, loc_, operand, tiled_mma, tile,
                                          mlir::IntegerAttr());
  }

  // What is left of K after the last whole tile along it (GemmRecipe::tail_k):
  // multiplied once, after the loop.
  //
  // XTile's loop has one step more for it, whose tiles stick out of A and of
  // B along K, and it has that step multiply zeros in place of what sticks
  // out. The kernel does not read what sticks out. The tail goes in up to
  // two steps: what whole matrix instructions cover, and then one matrix
  // instruction along K of which only a part exists.
  //
  // The tail runs once in a block where the loop runs many times, so it is
  // kept simple: every step loads its tiles straight from the buffers and
  // multiplies them, with registers of its own.
  void EmitTail() {
    if (r_.tail_k == 0) {
      return;
    }
    const Steps& steps = *r_.steps;
    mlir::Value index = mlir::arith::ConstantIndexOp::create(
        b_, loc_, steps.first + steps.count * steps.stride);
    mlir::Value induction_variable = r_.loop.getInductionVar();
    mapping_.map(induction_variable, index);
    for (mlir::Operation& op : *r_.loop.getBody()) {
      if (IsIndexComputation(op)) {
        b_.clone(op, mapping_);
      }
    }
    const int64_t whole = r_.tail_k / r_.mma.k * r_.mma.k;
    if (whole > 0) {
      EmitTailStep({.first = 0, .size = whole}, /*valid=*/whole);
    }
    if (r_.tail_k > whole) {
      EmitTailStep({.first = whole, .size = r_.mma.k},
                   /*valid=*/r_.tail_k - whole);
    }
  }

  // Multiplies the range `k` of the tiles that the tail's step of XTile's
  // loop reads, of which the first `valid` along K exist, and adds the
  // product to the accumulator. EmitTail() has emitted the index
  // computations of the step.
  //
  // Where less than the range exists, the threads that hold what does not
  // exist do not load: their registers stay zero, which adds nothing to the
  // product. The values are then loaded one at a time, so that every load is
  // of one value, which exists or does not. Operations of the function on a
  // tile (see EmitOperandOps()) come before its zeros, so those threads get
  // their zeros back after them.
  void EmitTailStep(RangeOfK k, int64_t valid) {
    const MmaRule& mma = r_.mma;
    const bool partial = valid < k.size;
    const int64_t k_steps = k.size / mma.k;
    const int64_t k_group =
        partial ? 1 : LargestGroup(k_steps, MaxValuesAtOnce(b_.getF32Type()));
    auto lhs = mlir::cast<xtile::TiledBufferInterface>(r_.lhs.getOperation());
    auto rhs = mlir::cast<xtile::TiledBufferInterface>(r_.rhs.getOperation());

    auto zero = [&](mlir::Value registers) {
      mlir::VectorType type =
          mlir::VectorType::get({SizeOf(registers)}, b_.getF32Type());
      fly::MemRefStoreVecOp::create(
          b_, loc_,
          mlir::arith::ConstantOp::create(b_, loc_, b_.getZeroAttr(type)),
          registers);
    };

    mlir::Value a_regs;
    for (const Part& part : parts_) {
      // The order along N is the one of the part, so that the accumulator of
      // the part is laid out for these instructions too.
      mlir::Value tiled_mma = EmitTiledMma(part.n_group, k_group);
      if (a_regs == nullptr) {
        // The registers of A are the same in every part.
        mlir::Value copy_atom =
            EmitCopyAtom(r_.a_dims[1] == 1 ? k_group : 1,
                         /*through_descriptor=*/descriptor_a_ != nullptr);
        mlir::Type layout = Layout(TiledOf(tiled_mma).get_layoutA_TV());
        mlir::Value copy =
            EmitTiledCopy(copy_atom, layout, mma.tile_m(), mma.k * k_group);
        a_regs = EmitRegisters(fly::MmaOperand::A, tiled_mma,
                               FirstTile(lhs, r_.a_dims, RangeOfA(k)));
        mlir::Value only_if;
        if (partial) {
          zero(a_regs);
          only_if = EmitValidity(layout, mma.tile_m(), valid);
        }
        EmitLoad(lhs, r_.a_dims, descriptor_a_, copy_atom, copy, a_regs,
                 RangeOfA(k), only_if);
        EmitOperandOps(r_.lhs, r_.lhs_ops, r_.lhs_operand, a_regs, only_if);
      }
      const int64_t at_once =
          partial ? 1 : r_.b_dims[1] == 1 ? k_group : part.n_group;
      mlir::Value copy_atom = EmitCopyAtom(
          at_once, /*through_descriptor=*/descriptor_b_ != nullptr);
      mlir::Type layout = Layout(TiledOf(tiled_mma).get_layoutB_TV());
      const int64_t rows = mma.tile_n() * part.n_group;
      mlir::Value copy =
          EmitTiledCopy(copy_atom, layout, rows, mma.k * k_group);
      mlir::Value b_regs =
          EmitRegisters(fly::MmaOperand::B, tiled_mma,
                        FirstTile(rhs, r_.b_dims, RangeOfB(part, k)));
      mlir::Value only_if;
      if (partial) {
        zero(b_regs);
        only_if = EmitValidity(layout, rows, valid);
      }
      EmitLoad(rhs, r_.b_dims, descriptor_b_, copy_atom, copy, b_regs,
               RangeOfB(part, k), only_if);
      EmitOperandOps(r_.rhs, r_.rhs_ops, r_.rhs_operand, b_regs, only_if);
      fly::GemmOp::create(b_, loc_, mma_atom_, part.c_regs,
                          mlir::ValueRange{a_regs}, mlir::ValueRange{b_regs},
                          part.c_regs, fly::GemmTraversalOrderAttr(),
                          LastOrder(part, k_steps));
    }
    last_k_steps_ = k_steps;
  }

  // Whether what this thread holds of an operand of one matrix instruction
  // lies in the first `valid` places along K.
  //
  // `layout` says which element of the operand a thread holds as its value
  // number v: element (thread, v) of the layout is the index of the element
  // in the `rows` x K operand, whose rows come first. With the matrix
  // instruction of the rule a thread holds one place along K (see
  // MatchTail()), so its first value stands for all of them.
  mlir::Value EmitValidity(mlir::Type layout, int64_t rows, int64_t valid) {
    const mlir::Attribute leaves[] = {fly::LeafAttr::getDynamic(context_),
                                      fly::LeafAttr::getStatic(context_, 0)};
    mlir::Value first_value = fly::MakeIntTupleOp::create(
        b_, loc_,
        fly::IntTupleType::get(fly::IntTupleAttr::get(
            context_, mlir::ArrayAttr::get(context_, leaves))),
        mlir::ValueRange{thread_number_});
    mlir::Value element = fly::GetScalarOp::create(
        b_, loc_,
        fly::Crd2IdxOp::create(b_, loc_, first_value, Static(layout)));
    const unsigned width =
        mlir::cast<mlir::IntegerType>(element.getType()).getWidth();
    mlir::Value place = mlir::arith::DivUIOp::create(
        b_, loc_, element,
        mlir::arith::ConstantIntOp::create(b_, loc_, rows, width));
    return mlir::arith::CmpIOp::create(
        b_, loc_, mlir::arith::CmpIPredicate::ult, place,
        mlir::arith::ConstantIntOp::create(b_, loc_, valid, width));
  }

  // The loop over the contracted dimension: load a tile of A and of B,
  // multiply, and add to the accumulator.
  //
  // A load takes much longer to arrive than to issue. So a step issues the
  // loads of the step after it before it multiplies, and they travel while
  // the matrix instructions run:
  //
  //   load the tiles of the first step into the registers for the next tile
  //   for every step but the last:
  //     make the next tile the one to multiply
  //     load the tiles of the step that follows
  //     (scheduling barrier)
  //     multiply
  //     (scheduling barrier)
  //   make the next tile the one to multiply
  //   multiply
  //
  // "Make the next tile the one to multiply" moves nothing: A and B have two
  // sets of registers, and the set that was loaded ahead becomes the set to
  // multiply while the other one becomes free for the loads (EmitAdvance()).
  // For that the kernel's loop runs two steps per iteration, one for each
  // way round, and a step that is left over follows the loop. Copying the
  // registers instead costs an instruction per register in every step, and
  // makes the step wait for all its loads before it ends; the compiler only
  // removes such copies where it unrolls the loop itself, which it does for
  // short steps only.
  //
  // A staged operand (see EmitStaging()) takes one step more: its tile is
  // fetched from the buffer two steps ahead, and one step ahead it goes
  // through shared memory into the registers for the next tile:
  //
  //   fetch the tile of the first step; load the tiles that are not staged
  //   put the fetched tile through shared memory
  //   fetch the tile of the second step
  //   for every step but the last two:
  //     make the next tile the one to multiply
  //     put the fetched tile through shared memory
  //     fetch the tile two steps on; load the tiles of the step that follows
  //     (scheduling barrier)
  //     multiply
  //     (scheduling barrier)
  //   the same for the last step but one, without the fetch
  //   make the next tile the one to multiply
  //   multiply
  //
  // The loop has no step that fetches nothing, so that it needs no test for
  // one. With LoadPath::kSharedMemoryInterleaved the memory instructions of a
  // step of the loop are issued among its matrix instructions instead of
  // before them, see EmitInterleaving().
  //
  // All of this needs the number of steps. A loop whose bounds are not
  // constants loads and multiplies in the same step.
  void EmitLoop() {
    mlir::scf::ForOp loop = r_.loop;
    mlir::Value lower = mapping_.lookup(loop.getLowerBound());
    mlir::Value step = mapping_.lookup(loop.getStep());
    const std::optional<Steps>& steps = r_.steps;

    if (!steps.has_value()) {
      mlir::scf::ForOp kernel_loop = mlir::scf::ForOp::create(
          b_, loop.getLoc(), lower, mapping_.lookup(loop.getUpperBound()), step,
          mlir::ValueRange{});
      mlir::OpBuilder::InsertionGuard guard(b_);
      b_.setInsertionPoint(kernel_loop.getBody()->getTerminator());
      EmitLoads(kernel_loop.getInductionVar(), Phase::kLoad,
                Registers::kCurrent);
      EmitOperands();
      EmitGemm();
      return;
    }
    if (steps->count == 0) {
      return;
    }

    auto index = [&](int64_t value) -> mlir::Value {
      return mlir::arith::ConstantIndexOp::create(b_, loc_, value);
    };
    const bool staged = staged_a_.has_value() || staged_b_.has_value();
    // The value of the induction variable in the last step.
    const int64_t last = steps->first + (steps->count - 1) * steps->stride;

    if (staged) {
      EmitLoads(lower, Phase::kFetch, Registers::kNext);
    }
    EmitLoads(lower, Phase::kLoad, Registers::kNext);
    EmitStagedStores();
    EmitStagedReads();
    if (steps->count > 1) {
      if (staged) {
        EmitLoads(index(steps->first + steps->stride), Phase::kFetch,
                  Registers::kNext);
      }
      // The loop runs the steps that have something to fetch: all but the
      // last, and with a staged operand all but the last two. It runs them
      // two per iteration, so that the sets of registers are the same way
      // round in every iteration, and stops before the index of the first
      // step that it does not run. A step that is left over follows it.
      const int64_t looped = steps->count - (staged ? 2 : 1);
      const int64_t pairs = looped / 2;
      if (pairs > 0) {
        mlir::Value two_steps = index(2 * steps->stride);
        mlir::scf::ForOp kernel_loop = mlir::scf::ForOp::create(
            b_, loop.getLoc(), lower,
            index(steps->first + 2 * pairs * steps->stride), two_steps,
            mlir::ValueRange{});
        mlir::OpBuilder::InsertionGuard guard(b_);
        b_.setInsertionPoint(kernel_loop.getBody()->getTerminator());
        EmitStep(mlir::arith::AddIOp::create(
                     b_, loc_, kernel_loop.getInductionVar(), step),
                 step, /*fetch=*/staged);
        EmitStep(mlir::arith::AddIOp::create(
                     b_, loc_, kernel_loop.getInductionVar(), two_steps),
                 step, /*fetch=*/staged);
      }
      if (looped % 2 == 1) {
        EmitStep(index(steps->first + looped * steps->stride), step,
                 /*fetch=*/staged);
      }
      if (staged) {
        // The last step but one: nothing is left to fetch.
        EmitStep(index(last), step, /*fetch=*/false);
      }
    }
    EmitAdvance();
    EmitOperands();
    EmitGemm(/*last=*/r_.tail_k == 0);
    last_k_steps_ = r_.tile_k / r_.mma.k;
  }

  // A step of the loop but the last: multiplies the tiles that were loaded
  // ahead, and loads the tiles of the step that follows, whose induction
  // variable has the value `next`. With `fetch`, also fetches the staged
  // tiles of the step after that one, `step` further on.
  void EmitStep(mlir::Value next, mlir::Value step, bool fetch) {
    EmitAdvance();
    EmitOperands();
    EmitLoads(next, Phase::kLoad, Registers::kNext);
    EmitStagedStores();
    if (fetch) {
      EmitLoads(mlir::arith::AddIOp::create(b_, loc_, next, step),
                Phase::kFetch, Registers::kNext);
    }
    EmitStagedReads();
    // The order below is for a step that fetches.
    if (fetch && r_.load_path == LoadPath::kSharedMemoryInterleaved) {
      EmitGemm();
      EmitInterleaving();
      EmitSchedulingBarrier();
    } else {
      EmitSchedulingBarrier();
      EmitGemm();
      EmitSchedulingBarrier();
    }
  }

  // Keeps the compiler's instruction scheduler from moving an instruction
  // from one side of this point to the other. The loads of the next tile are
  // worth issuing early only if the matrix instructions run while they are
  // under way; left to itself, the scheduler puts what needs the loaded values
  // (the hand-over of the next tile) among the matrix instructions, and the
  // wave waits there for the loads it has just issued.
  void EmitSchedulingBarrier() {
    mlir::ROCDL::SchedBarrier::create(b_, loc_,
                                      mlir::ROCDL::SchedGroupMask::none);
  }

  // What EmitLoads() emits for a step: the loads of the operands that are not
  // staged, or the fetches of those that are.
  enum class Phase { kLoad, kFetch };

  // Which registers a load fills: the ones of the tile that is multiplied, or
  // the ones of the tile that is loaded ahead.
  enum class Registers { kCurrent, kNext };

  // The number of the set of registers that `registers` is at this point of
  // the kernel.
  int SetOf(Registers registers) const {
    return registers == Registers::kCurrent ? current_set_ : 1 - current_set_;
  }

  // Emits the index computations of the step of the loop whose induction
  // variable has the value `index`, and loads the step's tiles of A and of B
  // into `registers` (Phase::kLoad, the operands that are not staged), or
  // fetches them from the buffer (Phase::kFetch, the operands that are).
  void EmitLoads(mlir::Value index, Phase phase, Registers registers) {
    mlir::Value induction_variable = r_.loop.getInductionVar();
    mapping_.map(induction_variable, index);
    const int set = SetOf(registers);
    for (mlir::Operation& op : *r_.loop.getBody()) {
      if (IsIndexComputation(op)) {
        b_.clone(op, mapping_);
        continue;
      }
      const bool is_lhs = &op == r_.lhs.getOperation();
      if (!is_lhs && &op != r_.rhs.getOperation()) {
        continue;
      }
      auto tile = mlir::cast<xtile::TiledBufferInterface>(&op);
      const std::optional<Staged>& staged = is_lhs ? staged_a_ : staged_b_;
      if (staged.has_value()) {
        if (phase == Phase::kFetch) {
          EmitFetch(*staged, tile);
        }
      } else if (phase == Phase::kLoad) {
        if (is_lhs) {
          EmitLoad(tile, r_.a_dims, descriptor_a_, copy_atom_a_, copy_a_,
                   a_sets_[set]);
        } else {
          for (const Part& part : parts_) {
            EmitLoad(tile, r_.b_dims, descriptor_b_, part.copy_atom_b,
                     part.copy_b, part.b_sets[set], RangeOfB(part));
          }
        }
      }
    }
  }

  // An operand that is staged: a wave fetches its share of a tile from the
  // buffer in the order of memory, stores it to shared memory, and reads it
  // back from there in the arrangement that the matrix instruction wants.
  //
  // The matrix instruction wants neighbouring threads to hold different rows
  // of the operand. Where K is contiguous in memory, a direct load therefore
  // has every thread read from another row than its neighbour, and such a
  // load takes much longer to arrive than one whose threads read one after
  // the other along a row. Shared memory does not care about the order.
  // Whether that is worth the two instructions more per load depends on the
  // tiling and on the product, which is why this is a choice (LoadPath).
  //
  // The share of a wave is `strip` rows out of every `period` rows of the
  // tile (the rows of its matrix instruction), each `run` values along K.
  // Every wave has its own copy in shared memory, so no wave has to wait for
  // another: the waves that share rows keep them in different areas.
  struct Staged {
    // The buffer descriptor of the buffer, or null.
    mlir::Value descriptor;
    // The copies from the buffer and to shared memory. Each moves as many
    // values that are next to each other as one instruction can
    // (StagingPlan::width), and gives each thread of a wave its values of a
    // strip.
    mlir::Value fetch_atom;
    mlir::Value fetch;
    mlir::Value store_atom;
    mlir::Value store;
    // The strips of this wave in a tile: how they lie in the buffer, and
    // where the first one starts after the start of the tile (an index).
    fly::LayoutType strips_in_buffer;
    mlir::Value first_strip_in_buffer;
    // The same strips in shared memory, and the whole tile there (of which
    // only this wave's strips are filled).
    mlir::Value strips_in_memory;
    mlir::Value tile_in_memory;
    // Where a thread keeps what it fetched until it stores it.
    mlir::Value registers;
  };

  // Sets up the staging of the tiles that `op` reads, whose dimension i is
  // dimension `dims[i]` of the buffer; dimension 1 (K) is the contiguous one.
  // `descriptor` is the buffer descriptor of the buffer, or null. A matrix
  // instruction covers `strip` rows; `waves_along` of them lie side by side
  // along the rows of the tile and this thread's wave is number `wave_along`
  // (an index) of them, `waves_across` and `wave_across` along the other
  // dimension of C. `plan` is the plan for these tiles, see PlanStaging().
  Staged EmitStaging(xtile::TiledBufferInterface op, std::array<int, 2> dims,
                     mlir::Value descriptor, int64_t strip, int64_t waves_along,
                     int64_t waves_across, mlir::Value wave_along,
                     mlir::Value wave_across, const StagingPlan& plan) {
    llvm::ArrayRef<int64_t> tile = op.getFullTileShape();
    const int64_t size = tile[dims[0]];
    const int64_t run = tile[dims[1]];
    const int64_t width = plan.width;
    // The threads of a wave fetch `rows_at_once` rows with one instruction.
    const int64_t rows_at_once = plan.rows_at_once;
    const int64_t period = strip * waves_along;
    // A row in shared memory, and the tile of one wave across.
    const int64_t row = run;
    const int64_t area = size * row;
    const int64_t bytes = plan.bytes;

    auto index = [&](int64_t value) -> mlir::Value {
      return mlir::arith::ConstantIndexOp::create(b_, loc_, value);
    };
    Staged staged;
    staged.descriptor = descriptor;
    staged.fetch_atom = EmitCopyAtom(width, descriptor != nullptr);
    staged.store_atom = EmitCopyAtom(width);
    // Thread (i, j) of a wave holds values i * width .. i * width + width - 1
    // of row j of a piece of `rows_at_once` rows. An element (x0, x1) of a
    // piece is at x0 + rows_at_once * x1.
    auto tiled_copy = [&](mlir::Value copy_atom) -> mlir::Value {
      return fly::MakeTiledCopyOp::create(
          b_, loc_, copy_atom,
          Static(fly::LayoutType::get(
              Tuple({Ints({run / width, rows_at_once}), Int(width)}),
              Tuple({Ints({rows_at_once * width, 1}), Int(rows_at_once)}))),
          Pieces(rows_at_once, run));
    };
    staged.fetch = tiled_copy(staged.fetch_atom);
    staged.store = tiled_copy(staged.store_atom);

    // Row i of strip s of the wave is `period * s + i` rows after the wave's
    // first row.
    auto strips = [&](int64_t row_stride) {
      return fly::LayoutType::get(
          Tuple({Ints({strip, size / period}), Int(run)}),
          Tuple({Ints({row_stride, period * row_stride}), Int(1)}));
    };
    const int64_t buffer_row = op.getBuffer().getType().getDimSize(1);
    staged.strips_in_buffer = strips(buffer_row);
    staged.first_strip_in_buffer = mlir::arith::MulIOp::create(
        b_, loc_, wave_along, index(strip * buffer_row));

    // Aligned for the widest copy, which is the one that stores and reads it.
    const mlir::NamedAttribute allocation[] = {
        b_.getNamedAttr("allocBytes", b_.getI64IntegerAttr(bytes)),
        b_.getNamedAttr("allocAlign",
                        b_.getI64IntegerAttr(kWidestCopyBits / 8))};
    mlir::Value memory = fly::MakePtrOp::create(
        b_, loc_,
        fly::PointerType::get(
            b_.getF32Type(),
            fly::AddressSpaceAttr::get(context_, fly::AddressSpace::Shared)),
        mlir::ValueRange{}, b_.getDictionaryAttr(allocation));
    mlir::Value area_start =
        mlir::arith::MulIOp::create(b_, loc_, wave_across, index(area));
    staged.tile_in_memory = fly::MakeViewOp::create(
        b_, loc_,
        fly::AddOffsetOp::create(b_, loc_, memory, IntTuple(area_start, 32)),
        Static(fly::LayoutType::get(Ints({size, run}), Ints({row, 1}))));
    mlir::Value first_strip = mlir::arith::AddIOp::create(
        b_, loc_, area_start,
        mlir::arith::MulIOp::create(b_, loc_, wave_along, index(strip * row)));
    staged.strips_in_memory = fly::MakeViewOp::create(
        b_, loc_,
        fly::AddOffsetOp::create(b_, loc_, memory, IntTuple(first_strip, 32)),
        Static(strips(row)));

    mlir::Value from = fly::TiledCopyPartitionSrcOp::create(
        b_, loc_, staged.fetch,
        fly::MakeViewOp::create(b_, loc_,
                                descriptor != nullptr ? descriptor : Buffer(op),
                                Static(staged.strips_in_buffer)),
        lane_);
    staged.registers =
        fly::MakeFragmentLikeOp::create(b_, loc_, from, mlir::TypeAttr());
    return staged;
  }

  // Fetches this wave's share of the tile that `op` reads from the buffer,
  // in the order of memory.
  void EmitFetch(const Staged& staged, xtile::TiledBufferInterface op) {
    mlir::Value copy_atom = staged.fetch_atom;
    mlir::Value first;
    if (staged.descriptor != nullptr) {
      // As in EmitLoad(): the start of the tile is the offset that all
      // threads share. Where the strips of the wave start stays with the
      // offsets of the threads, which do not change in the loop.
      copy_atom = fly::AtomSetValueOp::create(
          b_, loc_, copy_atom, "soffset",
          mlir::arith::IndexCastOp::create(b_, loc_, b_.getI32Type(),
                                           EmitTileStart(op)));
      first =
          fly::AddOffsetOp::create(b_, loc_, staged.descriptor,
                                   IntTuple(staged.first_strip_in_buffer, 32));
    } else {
      first = fly::AddOffsetOp::create(
          b_, loc_, Buffer(op),
          IntTuple(mlir::arith::AddIOp::create(b_, loc_, EmitTileStart(op),
                                               staged.first_strip_in_buffer),
                   64));
    }
    mlir::Value strips = fly::MakeViewOp::create(
        b_, loc_, first, Static(staged.strips_in_buffer));
    mlir::Value from = fly::TiledCopyPartitionSrcOp::create(
        b_, loc_, staged.fetch, strips, lane_);
    fly::CopyOp::create(b_, loc_, copy_atom, from, staged.registers,
                        mlir::Value());
  }

  // Stores what was fetched of the staged operands to shared memory.
  void EmitStagedStores() {
    for (const std::optional<Staged>* staged : {&staged_a_, &staged_b_}) {
      if (!staged->has_value()) {
        continue;
      }
      mlir::Value to = fly::TiledCopyPartitionDstOp::create(
          b_, loc_, (*staged)->store, (*staged)->strips_in_memory, lane_);
      fly::CopyOp::create(b_, loc_, (*staged)->store_atom, (*staged)->registers,
                          to, mlir::Value());
    }
  }

  // Reads the tiles of the staged operands from shared memory into the
  // registers for the next tile. A wave reads only what it stored itself, and
  // shared memory serves the accesses of a wave in their order, so nothing
  // has to wait between the stores and the reads.
  void EmitStagedReads() {
    const int set = SetOf(Registers::kNext);
    if (staged_a_.has_value()) {
      EmitLoadOfTile(copy_atom_a_, copy_a_, staged_a_->tile_in_memory,
                     a_sets_[set]);
    }
    if (staged_b_.has_value()) {
      // A staged B has its K contiguous, and is one part.
      const Part& part = parts_.front();
      EmitLoadOfTile(part.copy_atom_b, part.copy_b, staged_b_->tile_in_memory,
                     part.b_sets[set]);
    }
  }

  // Tells the compiler's instruction scheduler the order of the memory
  // instructions and the matrix instructions that were emitted since the last
  // scheduling barrier, for a step that fetches: the memory instructions
  // spread evenly among the matrix instructions, each after a matrix
  // instruction. The loads that are not staged come first, then store, fetch,
  // store, fetch, ..., then the reads from shared memory.
  //
  // A wave issues one instruction at a time. With all memory instructions of
  // a long step in front, its matrix instructions start only once the last of
  // them is issued; a matrix instruction takes several cycles in which the
  // wave can issue a memory instruction for free. Where they were tried (f32
  // on an MI355X), denser spreads and other orders were not faster, and
  // steps of few matrix instructions were faster with the memory
  // instructions in front, which is LoadPath::kSharedMemory.
  void EmitInterleaving() {
    using Kind = mlir::ROCDL::SchedGroupMask;
    std::vector<Kind> order(counts_.loads, Kind::vmem_read);
    for (int64_t i = 0; i < counts_.fetches; ++i) {
      order.push_back(Kind::ds_write);
      order.push_back(Kind::vmem_read);
    }
    order.insert(order.end(), counts_.reads, Kind::ds_read);

    auto group = [&](Kind kind, int64_t size) {
      mlir::ROCDL::SchedGroupBarrier::create(
          b_, loc_, kind, static_cast<uint32_t>(size), uint32_t{0});
    };
    const int64_t total = order.size();
    const int64_t mmas = counts_.mmas;
    // The last matrix instructions have no memory instruction after them, so
    // that what the reads fetch is there when the next step starts. How many
    // is a measured choice and no fact of the device: 4 was the fastest for
    // f32 on an MI355X, and a step of fewer than 8 matrix instructions is
    // too short to keep any back.
    constexpr int64_t kMmasAfterLastRead = 4;
    const int64_t span = std::max<int64_t>(
        1, mmas - (mmas >= 2 * kMmasAfterLastRead ? kMmasAfterLastRead : 0));
    int64_t placed = 0;
    for (int64_t i = 0; i < mmas; ++i) {
      group(Kind::mfma_wmma, 1);
      const int64_t due = std::min(total, ((i + 1) * total + span - 1) / span);
      while (placed < due) {
        int64_t same = 1;
        while (placed + same < due && order[placed + same] == order[placed]) {
          ++same;
        }
        group(order[placed], same);
        placed += same;
      }
    }
  }

  // Tells the compiler's instruction scheduler to issue the stores of the
  // tile of C among the matrix instructions of the last multiplication,
  // each soon after what it stores is complete. For a kernel with an
  // epilogue.
  //
  // A store takes long to arrive, and a block ends when its last store has.
  // The matrix instructions of the last multiplication complete the
  // accumulator group by group (see LastOrder()), and then the values that
  // a thread holds of a group are final and are stored `n_group` at a time.
  // Issued among the instructions of the groups after it, the stores of a
  // group travel while those run, and only the stores of the last group are
  // left for the end. What the epilogue computes of a group comes before
  // its stores, which need it.
  //
  // Without an epilogue the compiler's scheduler finds such an order itself,
  // and telling it this one gains nothing. With an epilogue it issues every
  // store after the last matrix instruction. Measured for f32 on an MI355X
  // over every kernel that the autotuner offers: at 4096x256x4096 the
  // kernels within 5% of the fastest took 1.9 to 2.3 us of 77 more with an
  // epilogue than without when the stores were left to the scheduler, and
  // take the same with this order and LastOrder(). At 1024x1024x1024 and
  // 1024x64x1024, whose output is small, the order makes no difference to
  // the kernels that are in the running.
  //
  // The stores of a group come a few matrix instructions into the group that
  // follows, not straight after their own: a result takes a few cycles to
  // leave the matrix unit, in which the wave can issue matrix instructions
  // but nothing that reads the result.
  void EmitStoreInterleaving() {
    if (last_k_steps_ == 0) {
      return;
    }
    using Kind = mlir::ROCDL::SchedGroupMask;
    const MmaRule& mma = r_.mma;
    // The values of C that a thread holds of one matrix instruction: one
    // store each, of the group's `n_group` values along N.
    const int64_t stores = mma.m * mma.n / mma.wave_size;
    auto group = [&](Kind kind, int64_t size) {
      if (size > 0) {
        mlir::ROCDL::SchedGroupBarrier::create(
            b_, loc_, kind, static_cast<uint32_t>(size), uint32_t{0});
      }
    };
    for (const Part& part : parts_) {
      const int64_t positions =
          (r_.tile_m / mma.tile_m()) * (part.size / mma.tile_n());
      const int64_t groups = positions / part.n_group;
      const int64_t mmas = part.n_group * last_k_steps_;
      // The stores of a group come `lag` matrix instructions into the group
      // after it; the ones of the last group come last. Four is a measured
      // choice: eight was level with it.
      const int64_t lag = groups > 1 ? std::min<int64_t>(4, mmas) : 0;
      for (int64_t i = 0; i < groups; ++i) {
        group(Kind::mfma_wmma, i == 0            ? mmas + lag
                               : i + 1 == groups ? mmas - lag
                                                 : mmas);
        group(Kind::vmem_write, stores);
      }
    }
  }

  // The order of the matrix instructions of the last multiplication of
  // `part`, which runs `k_steps` of them along K at every place of the
  // accumulator: a layout that maps the position of an instruction in the
  // order to its place, M first, then N, then K, as fly.gemm takes it.
  //
  // FlyDSL's own order goes over K last: every place once, then every place
  // again. No value of C is final before the last of those passes, so the
  // stores of the tile of C all wait for it. This order completes the
  // accumulator bit by bit, so that the stores can start while the
  // multiplication runs: group by group along N (the `n_group` places whose
  // values a thread stores together), at one place along M after the other,
  // and within a group all of K, with N innermost. A group is final when the
  // next one starts, and two instructions on the same accumulator are still
  // `n_group` instructions apart.
  //
  // Measured for f32 on an MI355X over every kernel that the autotuner
  // offers, each timed with both orders in turn: at 4096x256x4096 the
  // kernels within 5% of the fastest take 0.7 us of 79 less without an
  // epilogue and 1.2 to 1.6 us less with one (see EmitStoreInterleaving()),
  // and the fastest kernel 0.8 to 2.6 us less. At 1024x1024x1024 and
  // 1024x64x1024 the two orders are level. Larger groups along N, and this
  // order for every multiplication rather than the last, were not better.
  mlir::Value LastOrder(const Part& part, int64_t k_steps) {
    const MmaRule& mma = r_.mma;
    const int64_t places_m = r_.tile_m / mma.tile_m();
    const int64_t places_n = part.size / mma.tile_n();
    return Static(fly::LayoutType::get(
        Ints({part.n_group, k_steps, places_n / part.n_group, places_m}),
        Ints({places_m, places_m * places_n, places_m * part.n_group, 1})));
  }

  // Makes the tiles that were loaded ahead the tiles to multiply: the two
  // sets of registers change roles. Emits nothing; what is emitted after it
  // uses the sets the other way round.
  void EmitAdvance() { current_set_ = 1 - current_set_; }

  // Makes of the tiles of A and of B in the registers the operands of the
  // product: runs whatever the function does to a tile before it multiplies
  // it, see EmitOperandOps(). Emits nothing for a function that multiplies
  // the tiles as it reads them.
  void EmitOperands() {
    const int set = SetOf(Registers::kCurrent);
    EmitOperandOps(r_.lhs, r_.lhs_ops, r_.lhs_operand, a_sets_[set]);
    for (const Part& part : parts_) {
      EmitOperandOps(r_.rhs, r_.rhs_ops, r_.rhs_operand, part.b_sets[set]);
    }
  }

  // Tells the compiler's instruction scheduler to issue what EmitOperands()
  // emitted for a multiplication before the matrix instructions of that
  // multiplication, which were emitted just before this.
  //
  // Left alone, the compiler issues each of those instructions just before
  // the matrix instruction that takes its result, also across a scheduling
  // barrier. Matrix instructions follow each other without a wait only if
  // nothing else is issued in between. Measured for f32 on an MI355X at
  // 1024x1024x1024 with the five fastest kernels: one that scales A and
  // negates B took 5.2 to 9.6 us more than the plain kernel's 24 to 28 us
  // with those instructions among the matrix instructions, and 0.8 to 2.8 us
  // more with them in front.
  //
  // The order is one of its own (the second number of a group), next to the
  // orders of EmitInterleaving() and EmitStoreInterleaving(), which say
  // nothing about these instructions. A group takes the instructions of its
  // kind that are there, up to its size: the first one is given the most
  // that the operations can be, one instruction per operation and value.
  void EmitOperandsFirst() {
    const int set = SetOf(Registers::kCurrent);
    int64_t instructions = r_.lhs_ops.size() * SizeOf(a_sets_[set]);
    for (const Part& part : parts_) {
      instructions += r_.rhs_ops.size() * SizeOf(part.b_sets[set]);
    }
    if (instructions == 0) {
      return;
    }
    using Kind = mlir::ROCDL::SchedGroupMask;
    constexpr uint32_t kOrder = 1;
    mlir::ROCDL::SchedGroupBarrier::create(
        b_, loc_, Kind::valu, static_cast<uint32_t>(instructions), kOrder);
    mlir::ROCDL::SchedGroupBarrier::create(
        b_, loc_, Kind::mfma_wmma, static_cast<uint32_t>(counts_.mmas), kOrder);
  }

  // Multiplies the operands of the product in the registers and adds the
  // product to the accumulator, part by part. `last` for the multiplication
  // that completes the accumulator, see LastOrder().
  void EmitGemm(bool last = false) {
    const int set = SetOf(Registers::kCurrent);
    for (const Part& part : parts_) {
      fly::GemmOp::create(
          b_, loc_, mma_atom_, part.c_regs, mlir::ValueRange{a_sets_[set]},
          mlir::ValueRange{part.b_sets[set]}, part.c_regs,
          fly::GemmTraversalOrderAttr(),
          last ? LastOrder(part, r_.tile_k / r_.mma.k) : mlir::Value());
    }
    EmitOperandsFirst();
  }

  // A copy that moves `values` f32 values that are next to each other in
  // memory with one instruction: through a pointer, or through a buffer
  // descriptor (see EmitBufferDescriptor()).
  mlir::Value EmitCopyAtom(int64_t values, bool through_descriptor = false) {
    const int32_t bits = static_cast<int32_t>(32 * values);
    mlir::Type copy =
        through_descriptor
            ? mlir::Type(mlir::fly_rocdl::CopyOpCDNA3BufferCopyType::get(
                  context_, bits, /*cacheModifier=*/0))
            : mlir::Type(fly::CopyOpUniversalCopyType::get(context_, bits));
    return fly::MakeCopyAtomOp::create(
        b_, loc_, fly::CopyAtomType::get(copy, 32), int32_t{32});
  }

  // Returns a buffer descriptor for the buffer that `op` reads, or null if
  // the buffer is too large for one.
  //
  // A load through a pointer takes one 64-bit address per thread. The address
  // of a tile changes from one step of the loop to the next, so every load
  // then needs vector instructions that add the step to the addresses of the
  // threads, and they run on the unit that runs the matrix instructions: a
  // few of them between two matrix instructions cost as much time as a matrix
  // instruction. A load through a descriptor takes the address in two parts
  // that the hardware adds: a 32-bit offset per thread, which does not change
  // in the loop, and an offset that is the same for all threads and is
  // computed by the scalar unit, which is otherwise idle. EmitLoad() puts the
  // start of the tile there.
  mlir::Value EmitBufferDescriptor(xtile::TiledBufferInterface op) {
    mlir::MemRefType type = op.getBuffer().getType();
    // The offsets are 32 bits, in bytes, and the index arithmetic of the
    // kernel is signed.
    constexpr int64_t kMaxBytes = int64_t{1} << 31;
    if (!type.hasStaticShape() ||
        type.getNumElements() > kMaxBytes / int64_t{sizeof(float)}) {
      return nullptr;
    }
    // A raw descriptor: no stride, the size of the buffer as its bound, and
    // the flags that the instruction set defines for 32-bit data (data format
    // 7 in bits 12-14, number format 4 in bits 15-18). With the bound, a load
    // that reaches outside the buffer reads zeros instead of other memory.
    // The kernel has no such load; the bound costs nothing and keeps a
    // mistake from reading what does not belong to the buffer.
    constexpr int64_t kFlags = (7 << 12) | (4 << 15);
    const int64_t bytes = type.getNumElements() * int64_t{sizeof(float)};
    const mlir::Value arguments[] = {
        Buffer(op), mlir::arith::ConstantIntOp::create(b_, loc_, 0, 16),
        mlir::arith::ConstantIntOp::create(b_, loc_, bytes, 64),
        mlir::arith::ConstantIntOp::create(b_, loc_, kFlags, 32)};
    return fly::MakePtrOp::create(
        b_, loc_,
        fly::PointerType::get(
            b_.getF32Type(),
            mlir::fly_rocdl::BufferDescAddressAttr::get(context_)),
        mlir::ValueRange(arguments), mlir::DictionaryAttr());
  }

  // The copy whose threads each move the elements that `thread_value_layout`
  // gives them, out of every `rows` x `columns` piece of a tile, `copy_atom`
  // at a time.
  mlir::Value EmitTiledCopy(mlir::Value copy_atom,
                            mlir::Type thread_value_layout, int64_t rows,
                            int64_t columns) {
    mlir::Value layout = Static(thread_value_layout);
    mlir::Value pieces = Pieces(rows, columns);
    return fly::MakeTiledCopyOp::create(b_, loc_, copy_atom, layout, pieces);
  }

  // Copies this thread's share of the tile that `op` reads into `registers`.
  // Dimension i of the tile is dimension `dims[i]` of the buffer. `copy_atom`
  // is the one that `tiled_copy` was made of; it goes through `descriptor`,
  // the buffer descriptor of the buffer, unless that is null.
  // Copies `range` of the tile only. With `only_if`, a thread copies only
  // the elements for which that says so, see EmitValidity().
  void EmitLoad(xtile::TiledBufferInterface op, std::array<int, 2> dims,
                mlir::Value descriptor, mlir::Value copy_atom,
                mlir::Value tiled_copy, mlir::Value registers,
                const Range& range = {}, mlir::Value only_if = nullptr) {
    if (descriptor == nullptr) {
      EmitLoadOfTile(copy_atom, tiled_copy, EmitTile(op, dims, range),
                     registers, only_if);
      return;
    }
    // The tile at the start of the buffer gives every thread its offsets,
    // and the start of the tile is the offset that all threads share.
    mlir::Location loc = op->getLoc();
    copy_atom = fly::AtomSetValueOp::create(
        b_, loc, copy_atom, "soffset",
        mlir::arith::IndexCastOp::create(b_, loc, b_.getI32Type(),
                                         EmitTileStart(op, dims, range)));
    EmitLoadOfTile(copy_atom, tiled_copy,
                   fly::MakeViewOp::create(b_, loc, descriptor,
                                           Static(TileLayout(op, dims, range))),
                   registers, only_if);
  }

  // Copies this thread's share of `tile` into `registers`. `copy_atom` is
  // the one that `tiled_copy` was made of. With `only_if`, see EmitLoad().
  void EmitLoadOfTile(mlir::Value copy_atom, mlir::Value tiled_copy,
                      mlir::Value tile, mlir::Value registers,
                      mlir::Value only_if = nullptr) {
    mlir::Value from = fly::TiledCopyPartitionSrcOp::create(
        b_, loc_, tiled_copy, tile, thread_);
    mlir::Value to =
        fly::TiledCopyRetileOp::create(b_, loc_, tiled_copy, registers);
    mlir::Value predicate;
    if (only_if != nullptr) {
      // One flag for each element that the thread copies. All of them are
      // the same: see EmitValidity().
      predicate =
          fly::MakeFragmentLikeOp::create(b_, loc_, to,
                                          mlir::TypeAttr::get(b_.getI1Type()));
      mlir::VectorType flags =
          mlir::VectorType::get({SizeOf(predicate)}, b_.getI1Type());
      fly::MemRefStoreVecOp::create(
          b_, loc_, mlir::vector::BroadcastOp::create(b_, loc_, flags, only_if),
          predicate);
    }
    fly::CopyOp::create(b_, loc_, copy_atom, from, to, predicate);
  }

  // How many elements the registers or the view `memref` have.
  int64_t SizeOf(mlir::Value memref) {
    auto layout = mlir::cast<fly::LayoutAttr>(
        mlir::cast<fly::MemRefType>(memref.getType()).getLayout());
    return fly::core::size(layout.getRef()).staticValue();
  }

  // Returns the tile that `op` reads or writes, as a matrix whose dimension i
  // is dimension `dims[i]` of the buffer; with `range`, that range of it.
  mlir::Value EmitTile(xtile::TiledBufferInterface op, std::array<int, 2> dims,
                       const Range& range = {}) {
    mlir::Location loc = op->getLoc();
    // 64 bits, because a buffer may hold more than 2^31 elements.
    mlir::Value first = fly::AddOffsetOp::create(
        b_, loc, Buffer(op), IntTuple(EmitTileStart(op, dims, range), 64));
    return fly::MakeViewOp::create(b_, loc, first,
                                   Static(TileLayout(op, dims, range)));
  }

  // Returns where in its buffer the tile that `op` reads or writes starts,
  // as an index in elements.
  mlir::Value EmitTileStart(xtile::TiledBufferInterface op) {
    mlir::Location loc = op->getLoc();
    // The buffer is row-major, so element (i, j) is at i * columns + j.
    mlir::Value row_start = mlir::arith::MulIOp::create(
        b_, loc, EmitOffset(op, 0),
        mlir::arith::ConstantIndexOp::create(
            b_, loc, op.getBuffer().getType().getDimSize(1)));
    return mlir::arith::AddIOp::create(b_, loc, row_start, EmitOffset(op, 1));
  }

  // The same for `range` of the tile, whose dimension i is dimension
  // `dims[i]` of the buffer.
  mlir::Value EmitTileStart(xtile::TiledBufferInterface op,
                            std::array<int, 2> dims, const Range& range) {
    mlir::Value start = EmitTileStart(op);
    const int64_t strides[] = {op.getBuffer().getType().getDimSize(1), 1};
    const int64_t first = range.first[0] * strides[dims[0]] +
                          range.first[1] * strides[dims[1]];
    if (first == 0) {
      return start;
    }
    mlir::Location loc = op->getLoc();
    return mlir::arith::AddIOp::create(
        b_, loc, start, mlir::arith::ConstantIndexOp::create(b_, loc, first));
  }

  // An offset of `width` bits from the index `value`.
  mlir::Value IntTuple(mlir::Value value, unsigned width) {
    return fly::MakeIntTupleOp::create(
        b_, loc_,
        fly::IntTupleType::get(
            fly::IntTupleAttr::getLeafDynamic(context_, width)),
        mlir::ValueRange{mlir::arith::IndexCastOp::create(
            b_, loc_, b_.getIntegerType(width), value)});
  }

  // Returns where the tile of `op` starts in dimension `dim` of its buffer.
  //
  // A tile along M or along N that would stick out of its matrix starts
  // where the last tile that fits starts. It then covers a part of its
  // neighbour's elements too, and both blocks store the same values there:
  // an element of the product is the same sum in the same order whichever
  // tile it is computed in. The operand and the output move alike, see
  // MatchTiles().
  mlir::Value EmitOffset(xtile::TiledBufferInterface op, int dim) {
    const bool along_m =
        op.getOperation() == r_.lhs.getOperation()
            ? dim == r_.a_dims[0]
            : op.getOperation() != r_.rhs.getOperation() && dim == 0;
    const bool along_n =
        op.getOperation() == r_.rhs.getOperation()
            ? dim == r_.b_dims[0]
            : op.getOperation() != r_.lhs.getOperation() && dim == 1;
    return EmitOffset(op, dim, along_m, along_n);
  }

  // The same for a dimension of a buffer that runs along M of the product
  // if `along_m`, along N if `along_n`.
  mlir::Value EmitOffset(xtile::TiledBufferInterface op, int dim, bool along_m,
                         bool along_n) {
    mlir::Value offset = mapping_.lookup(op.getOffsets()[dim]);
    if (!(along_m && r_.shift_m) && !(along_n && r_.shift_n)) {
      return offset;
    }
    const int64_t last =
        op.getBuffer().getType().getDimSize(dim) - op.getFullTileShape()[dim];
    return mlir::arith::MinSIOp::create(
        b_, op->getLoc(), offset,
        mlir::arith::ConstantIndexOp::create(b_, op->getLoc(), last));
  }

  // Returns the tile of `op`'s shape at the start of the buffer; with
  // `range`, of the shape of that range of a tile.
  mlir::Value FirstTile(xtile::TiledBufferInterface op, std::array<int, 2> dims,
                        const Range& range = {}) {
    return fly::MakeViewOp::create(b_, loc_, Buffer(op),
                                   Static(TileLayout(op, dims, range)));
  }

  // The kernel argument that points to the buffer of `op`.
  mlir::Value Buffer(xtile::TiledBufferInterface op) {
    mlir::Value buffer = op.getBuffer();
    return mapping_.lookup(buffer);
  }

  // The layout of a tile of `op` whose dimension i is dimension `dims[i]` of
  // the buffer: its sizes, and how far apart neighbours are in the buffer.
  // With `range`, the layout of that range of a tile.
  fly::LayoutType TileLayout(xtile::TiledBufferInterface op,
                             std::array<int, 2> dims, const Range& range = {}) {
    const int64_t strides[] = {op.getBuffer().getType().getDimSize(1), 1};
    llvm::ArrayRef<int64_t> tile = op.getFullTileShape();
    int64_t sizes[] = {tile[dims[0]], tile[dims[1]]};
    for (int i = 0; i < 2; ++i) {
      if (range.size[i] != kWhole) {
        sizes[i] = range.size[i];
      }
    }
    return fly::LayoutType::get(Ints({sizes[0], sizes[1]}),
                                Ints({strides[dims[0]], strides[dims[1]]}));
  }

  // A value that is fully described by its type.
  mlir::Value Static(mlir::Type type) {
    return fly::StaticOp::create(b_, loc_, type);
  }

  template <typename CoreLayout>
  mlir::Type Layout(const CoreLayout& layout) {
    return fly::LayoutType::get(context_,
                                fly::LayoutAttr::get(context_, layout));
  }

  fly::IntTupleAttr Ints(std::initializer_list<int64_t> values) {
    llvm::SmallVector<mlir::Attribute> leaves;
    for (int64_t value : values) {
      leaves.push_back(fly::LeafAttr::getStatic(context_, value));
    }
    return fly::IntTupleAttr::get(context_,
                                  mlir::ArrayAttr::get(context_, leaves));
  }

  mlir::Attribute Int(int64_t value) {
    return fly::LeafAttr::getStatic(context_, value);
  }

  // A tuple of tuples and integers.
  fly::IntTupleAttr Tuple(std::initializer_list<mlir::Attribute> children) {
    return fly::IntTupleAttr::get(
        context_,
        mlir::ArrayAttr::get(context_, llvm::ArrayRef<mlir::Attribute>(
                                           children.begin(), children.size())));
  }

  // The divisor that cuts a matrix into pieces of `rows` x `columns`.
  mlir::Value Pieces(int64_t rows, int64_t columns) {
    auto extent = [&](int64_t size) -> mlir::Attribute {
      return fly::LayoutAttr::get(
          fly::IntTupleAttr::getLeafStatic(context_, size),
          fly::IntTupleAttr::getLeafStatic(context_, 1));
    };
    const mlir::Attribute extents[] = {extent(rows), extent(columns)};
    return Static(fly::TileType::get(
        fly::TileAttr::get(context_, mlir::ArrayAttr::get(context_, extents))));
  }

  // Not const: the accessors of MLIR's op handles are not.
  GemmRecipe r_;
  mlir::MLIRContext* context_;
  mlir::Location loc_;
  mlir::OpBuilder b_;
  // From the values of the entry function to the values of the kernel.
  mlir::IRMapping mapping_;

  // This thread's number in its block, as a value for FlyDSL's layouts and
  // as an i32, and its number in its wave.
  mlir::Value thread_;
  mlir::Value thread_number_;
  mlir::Value lane_;
  // The operands that are staged in shared memory.
  std::optional<Staged> staged_a_;
  std::optional<Staged> staged_b_;
  // How many instructions of each kind a thread runs in one step of the
  // loop: matrix instructions, loads of operands that are not staged, and
  // fetches (as many as stores) and reads of those that are.
  struct Counts {
    int64_t mmas = 0;
    int64_t loads = 0;
    int64_t fetches = 0;
    int64_t reads = 0;
  };
  Counts counts_;
  mlir::Value mma_atom_;
  // The copy of one f32, and the copies that the loads of A and of B are
  // made of.
  mlir::Value copy_atom_;
  mlir::Value copy_atom_a_;
  mlir::Value copy_a_;
  // The buffer descriptors of A and of B, null for a buffer that is read
  // through its pointer.
  mlir::Value descriptor_a_;
  mlir::Value descriptor_b_;
  // This thread's share of a tile of A, in two sets of registers that take
  // turns: set `current_set_` holds the tile that is being multiplied, the
  // other one the tile loaded ahead. The ones of B and the accumulator are
  // with the parts.
  std::array<mlir::Value, 2> a_sets_;
  int current_set_ = 0;
  // How many matrix instructions the last multiplication runs along K for
  // each place of the tile of C: the ones that complete the accumulator. 0
  // if the kernel multiplies in a loop only, see EmitStoreInterleaving().
  int64_t last_k_steps_ = 0;
  // The parts of the tile along N, see Emit().
  std::vector<Part> parts_;
};

class XTileLowerToFlyPass
    : public impl::XTileLowerToFlyPassBase<XTileLowerToFlyPass> {
 public:
  using XTileLowerToFlyPassBase::XTileLowerToFlyPassBase;

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    const se::RocmComputeCapability rocm_cc(gfx_version_);
    absl::StatusOr<mlir::ROCDL::ROCDLTargetAttr> target =
        GetFlyDslTarget(&getContext(), rocm_cc);
    if (!target.ok()) {
      module.emitError() << "xtile-lower-to-fly needs the chip to generate "
                            "the kernel for in its gfx_version option: "
                         << std::string(target.status().message());
      return signalPassFailure();
    }

    // Match everything before anything is changed, so that a function that
    // is not supported leaves the module as it was.
    std::optional<LoadPath> load_path = ParseLoadPath(load_path_);
    if (!load_path.has_value()) {
      module.emitError() << "xtile-lower-to-fly does not know the load path '"
                         << load_path_
                         << "': its load_path option is direct, shared_memory "
                            "or shared_memory_interleaved";
      return signalPassFailure();
    }

    // What the chip has of shared memory comes from the target, where FlyDSL
    // takes it from LLVM's description of the chip: the limit that the
    // backend enforces when it compiles the kernel.
    std::optional<int64_t> shared_memory_bytes;
    if (auto info = mlir::dyn_cast<fly::GPUTargetInfoAttrInterface>(*target)) {
      shared_memory_bytes =
          info.getResourceLimit(fly::KernelResourceAttr::get(
              &getContext(), fly::KernelResource::SharedMemory));
    }

    std::vector<GemmRecipe> recipes;
    for (xtile::EntryFuncOp entry : module.getOps<xtile::EntryFuncOp>()) {
      GemmRecipe recipe;
      recipe.entry = entry;
      recipe.load_path = *load_path;
      recipe.shared_memory_bytes = shared_memory_bytes;
      if (mlir::failed(MatchGemmRecipe(recipe, rocm_cc))) {
        return signalPassFailure();
      }
      recipes.push_back(std::move(recipe));
    }
    if (recipes.empty()) {
      return;
    }

    mlir::OpBuilder builder(&getContext());
    builder.setInsertionPointToEnd(module.getBody());
    const mlir::Attribute targets[] = {*target};
    mlir::gpu::GPUModuleOp gpu_module =
        mlir::gpu::GPUModuleOp::create(builder, module.getLoc(), kGpuModuleName,
                                       builder.getArrayAttr(targets));
    module->setAttr("gpu.container_module", builder.getUnitAttr());
    for (GemmRecipe& recipe : recipes) {
      KernelEmitter(recipe, gpu_module).Emit();
      recipe.entry.erase();
    }
  }
};

}  // namespace

std::optional<FlyGemmTileUnit> GetF32GemmTileUnit(
    const se::RocmComputeCapability& rocm_cc) {
  std::optional<MmaRule> rule = ChooseF32MmaRule(rocm_cc);
  if (!rule.has_value()) {
    return std::nullopt;
  }
  return FlyGemmTileUnit{rule->tile_m(), rule->tile_n(), rule->k};
}

}  // namespace xla::gpu
