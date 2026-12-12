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

#include <array>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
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
    "the FlyDSL lowering handles only a plain product of two f32 matrices: "
    "one loop that adds stablehlo.dot_general(xtile.extract, xtile.extract) "
    "to an accumulator, followed by one xtile.insert";

// The threads that run one matrix instruction together.
constexpr int64_t kWaveSize = 64;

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

  // What the instructions of a block cover together in one step.
  int64_t tile_m() const { return m * repeat_m; }
  int64_t tile_n() const { return n * repeat_n; }
  int64_t threads() const { return repeat_m * repeat_n * kWaveSize; }
};

// The rule for f32 products, and so far the only one: MFMA 16x16x4, two along
// M and two along N. Returns nullopt for a chip that the rule was not written
// for. The type of the instruction is not set: it needs a context, see
// GetF32Mfma().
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

// The type of the f32 matrix instruction of `rule`.
mlir::Type GetF32Mfma(mlir::MLIRContext* context, const MmaRule& rule) {
  mlir::Type f32 = mlir::Float32Type::get(context);
  return mlir::fly_rocdl::MmaOpCDNA3_MFMAType::get(context, rule.m, rule.n,
                                                   rule.k, f32, f32, f32);
}

// The parts of an XTile function that computes one tile of a matrix product:
//
//   accumulator = <constant>
//   for ...: accumulator += dot_general(extract(lhs), extract(rhs))
//   insert(accumulator)
struct GemmRecipe {
  xtile::EntryFuncOp entry;
  mlir::scf::ForOp loop;
  xtile::ExtractTileOp lhs;
  xtile::ExtractTileOp rhs;
  mlir::stablehlo::DotGeneralOp dot;
  mlir::arith::AddFOp add;
  xtile::InsertTileOp insert;
  // What every element of the accumulator starts at.
  llvm::APFloat init = llvm::APFloat(0.0f);

  // FlyDSL names the operands of a product A (M x K), B (N x K) and C (M x N).
  // These say which dimension of the lhs and of the rhs buffer is which.
  std::array<int, 2> a_dims = {0, 1};
  std::array<int, 2> b_dims = {1, 0};
  int64_t tile_m = 0;
  int64_t tile_n = 0;
  int64_t tile_k = 0;

  MmaRule mma;
  // One block computes one tile of C.
  int64_t num_blocks = 0;
};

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

// A tile-sized constant. The only one the lowering uses is the value that the
// accumulator starts at; any other use is an operation that is rejected.
bool IsTileConstant(mlir::Operation& op) {
  return mlir::isa<mlir::arith::ConstantOp>(op) &&
         mlir::isa<mlir::RankedTensorType>(op.getResult(0).getType());
}

mlir::LogicalResult MatchEntry(GemmRecipe& r) {
  xtile::EntryFuncOp entry = r.entry;
  if (entry.getScratchBufferCount() != 0 || entry.getHasSignalBuffer() ||
      entry.getHasRank()) {
    return entry.emitOpError()
           << "takes the buffers of a collective, but " << kSupported;
  }
  for (mlir::BlockArgument buffer : entry.getInputOutputBuffers()) {
    auto type = mlir::dyn_cast<mlir::MemRefType>(buffer.getType());
    if (!type || type.getRank() != 2 || !type.hasStaticShape() ||
        !type.getElementType().isF32() || !type.getLayout().isIdentity()) {
      return entry.emitOpError()
             << "takes a buffer of type " << buffer.getType()
             << ", but the FlyDSL lowering supports only 2-D f32 buffers "
                "with a static shape";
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
// neither one of them nor an index computation.
mlir::LogicalResult CollectOps(GemmRecipe& r,
                               std::vector<xtile::ExtractTileOp>& extracts) {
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
    return unsupported(op);
  }
  if (!r.loop || !r.insert) {
    return r.entry.emitOpError()
           << "has no " << (r.loop ? "xtile.insert" : "loop") << ": "
           << kSupported;
  }

  for (mlir::Operation& op : *r.loop.getBody()) {
    if (IsIndexComputation(op) || mlir::isa<mlir::scf::YieldOp>(op)) {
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
    if (auto add = mlir::dyn_cast<mlir::arith::AddFOp>(op); add && !r.add) {
      r.add = add;
      continue;
    }
    return unsupported(op);
  }
  if (!r.dot || !r.add) {
    return r.loop.emitOpError()
           << "does not accumulate a stablehlo.dot_general: " << kSupported;
  }
  return mlir::success();
}

// Checks that the loop does `accumulator += product` and that the insert
// stores the accumulator.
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

  mlir::Value result = loop.getResult(0);
  if (r.insert.getSource() != result || !result.hasOneUse()) {
    return r.insert.emitOpError()
           << "must store the accumulator of the loop, and nothing else may "
              "use it: "
           << kSupported;
  }
  return mlir::success();
}

// Checks that the product is one that the matrix instruction computes, and
// picks the instruction.
mlir::LogicalResult MatchDot(GemmRecipe& r,
                             llvm::ArrayRef<xtile::ExtractTileOp> extracts,
                             const se::RocmComputeCapability& rocm_cc) {
  mlir::stablehlo::DotGeneralOp dot = r.dot;
  r.lhs = dot.getLhs().getDefiningOp<xtile::ExtractTileOp>();
  r.rhs = dot.getRhs().getDefiningOp<xtile::ExtractTileOp>();
  // Extracts are accepted in the loop only, so with two of them these are the
  // two.
  if (!r.lhs || !r.rhs || r.lhs == r.rhs || extracts.size() != 2 ||
      !r.lhs.getResult().hasOneUse() || !r.rhs.getResult().hasOneUse()) {
    return dot.emitOpError()
           << "must multiply two tiles that the loop reads with xtile.extract "
              "and uses for nothing else: "
           << kSupported;
  }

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
  mma->instruction = GetF32Mfma(dot.getContext(), *mma);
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

// Checks that `op` reads or writes a whole tile that lies inside its buffer
// for every block and every iteration. XTile lets a tile reach past the end
// of its buffer and leaves it to the lowering to not touch that memory; this
// lowering copies whole tiles, so it needs a proof that it never happens.
mlir::LogicalResult MatchTile(GemmRecipe& r, xtile::TiledBufferInterface op) {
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
    if (offsets->lower < 0 || offsets->upper > size - tile[dim]) {
      return op->emitOpError()
             << "may reach outside its buffer in dimension " << dim
             << ": a tile of " << tile[dim] << " at offsets [" << offsets->lower
             << ", " << offsets->upper << "] in a dimension of " << size
             << "; the FlyDSL lowering does not support partial tiles";
    }
  }
  return mlir::success();
}

// Fills in `r`, whose entry function is set, or reports why the function is
// not a matrix product that the lowering supports.
mlir::LogicalResult MatchGemmRecipe(GemmRecipe& r,
                                    const se::RocmComputeCapability& rocm_cc) {
  std::vector<xtile::ExtractTileOp> extracts;
  if (mlir::failed(MatchEntry(r)) || mlir::failed(CollectOps(r, extracts)) ||
      mlir::failed(MatchAccumulation(r)) ||
      mlir::failed(MatchDot(r, extracts, rocm_cc))) {
    return mlir::failure();
  }
  for (mlir::Operation* tile :
       {r.lhs.getOperation(), r.rhs.getOperation(), r.insert.getOperation()}) {
    if (mlir::failed(
            MatchTile(r, mlir::cast<xtile::TiledBufferInterface>(tile)))) {
      return mlir::failure();
    }
  }
  const int64_t insert_shape[] = {r.tile_m, r.tile_n};
  if (r.insert.getFullTileShape() != llvm::ArrayRef<int64_t>(insert_shape)) {
    return r.insert.emitOpError()
           << "must store a tile of the shape of the product";
  }
  return mlir::success();
}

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
    mlir::Value thread = mlir::arith::IndexCastOp::create(
        b_, loc_, b_.getI32Type(),
        mlir::gpu::ThreadIdOp::create(b_, loc_, mlir::gpu::Dimension::x));
    thread_ = fly::MakeIntTupleOp::create(
        b_, loc_,
        fly::IntTupleType::get(fly::IntTupleAttr::getLeafDynamic(context_)),
        mlir::ValueRange{thread});

    // The instruction, repeated over the waves of the block: instruction
    // (i, j) of the `repeat_m` x `repeat_n` runs on wave i + repeat_m * j.
    // Which thread holds which element of a tile follows from this value.
    mma_atom_ = fly::MakeMmaAtomOp::create(
        b_, loc_, fly::MmaAtomType::get(mma.instruction));
    mlir::Value tiled_mma = fly::MakeTiledMmaOp::create(
        b_, loc_, mma_atom_,
        Static(fly::LayoutType::get(Ints({mma.repeat_m, mma.repeat_n, 1}),
                                    Ints({1, mma.repeat_m, 0}))),
        mlir::Value());
    auto tiled = mlir::cast<fly::TiledMmaType>(tiled_mma.getType()).getRef();

    // Copies of single f32 values, arranged so that each thread moves exactly
    // the elements that the instruction wants it to hold.
    copy_atom_ = fly::MakeCopyAtomOp::create(
        b_, loc_,
        fly::CopyAtomType::get(fly::CopyOpUniversalCopyType::get(context_, 32),
                               32),
        int32_t{32});
    copy_a_ =
        EmitTiledCopy(Layout(tiled.get_layoutA_TV()), mma.tile_m(), mma.k);
    copy_b_ =
        EmitTiledCopy(Layout(tiled.get_layoutB_TV()), mma.tile_n(), mma.k);
    copy_c_ = EmitTiledCopy(Layout(tiled.get_layoutC_TV()), mma.tile_m(),
                            mma.tile_n());

    // Registers for this thread's share of a tile of A, B and C. Only the
    // shape of the tile matters for them, so the tile at the start of the
    // buffer stands in for all tiles.
    auto lhs = mlir::cast<xtile::TiledBufferInterface>(r_.lhs.getOperation());
    auto rhs = mlir::cast<xtile::TiledBufferInterface>(r_.rhs.getOperation());
    auto out =
        mlir::cast<xtile::TiledBufferInterface>(r_.insert.getOperation());
    a_regs_ = fly::MmaMakeFragmentOp::create(
        b_, loc_, fly::MmaOperand::A, tiled_mma, FirstTile(lhs, r_.a_dims),
        mlir::IntegerAttr());
    b_regs_ = fly::MmaMakeFragmentOp::create(
        b_, loc_, fly::MmaOperand::B, tiled_mma, FirstTile(rhs, r_.b_dims),
        mlir::IntegerAttr());
    c_regs_ = fly::MmaMakeFragmentOp::create(b_, loc_, fly::MmaOperand::C,
                                             tiled_mma, FirstTile(out, {0, 1}),
                                             mlir::IntegerAttr());

    // The accumulator starts at the constant of the loop.
    mlir::VectorType accumulator_type = mlir::VectorType::get(
        {r_.tile_m * r_.tile_n / mma.threads()}, b_.getF32Type());
    fly::MemRefStoreVecOp::create(
        b_, loc_,
        mlir::arith::ConstantOp::create(
            b_, loc_, mlir::DenseElementsAttr::get(accumulator_type, r_.init)),
        c_regs_);

    // The body, in the order of the entry function.
    for (mlir::Operation& op : entry.getBody().front()) {
      if (IsIndexComputation(op)) {
        b_.clone(op, mapping_);
      } else if (&op == r_.loop.getOperation()) {
        EmitLoop();
      } else if (&op == r_.insert.getOperation()) {
        // Store the tile of C.
        mlir::Value tile = EmitTile(out, {0, 1});
        mlir::Value from =
            fly::TiledCopyRetileOp::create(b_, loc_, copy_c_, c_regs_);
        mlir::Value to = fly::TiledCopyPartitionDstOp::create(b_, loc_, copy_c_,
                                                              tile, thread_);
        fly::CopyOp::create(b_, loc_, copy_atom_, from, to, mlir::Value());
      } else if (mlir::isa<xtile::EntryFuncReturnOp>(op)) {
        mlir::gpu::ReturnOp::create(b_, loc_);
      }
    }
  }

 private:
  // The loop over the contracted dimension: load a tile of A and of B,
  // multiply, and add to the accumulator.
  void EmitLoop() {
    mlir::scf::ForOp loop = r_.loop;
    mlir::scf::ForOp kernel_loop = mlir::scf::ForOp::create(
        b_, loop.getLoc(), mapping_.lookup(loop.getLowerBound()),
        mapping_.lookup(loop.getUpperBound()), mapping_.lookup(loop.getStep()),
        mlir::ValueRange{});
    mlir::Value index = loop.getInductionVar();
    mlir::Value kernel_index = kernel_loop.getInductionVar();
    mapping_.map(index, kernel_index);

    mlir::OpBuilder::InsertionGuard guard(b_);
    b_.setInsertionPoint(kernel_loop.getBody()->getTerminator());
    mlir::Value a_tile;
    mlir::Value b_tile;
    for (mlir::Operation& op : *loop.getBody()) {
      if (IsIndexComputation(op)) {
        b_.clone(op, mapping_);
      } else if (&op == r_.lhs.getOperation()) {
        a_tile =
            EmitTile(mlir::cast<xtile::TiledBufferInterface>(&op), r_.a_dims);
      } else if (&op == r_.rhs.getOperation()) {
        b_tile =
            EmitTile(mlir::cast<xtile::TiledBufferInterface>(&op), r_.b_dims);
      } else if (&op == r_.add.getOperation()) {
        EmitLoad(copy_a_, a_tile, a_regs_);
        EmitLoad(copy_b_, b_tile, b_regs_);
        fly::GemmOp::create(b_, loc_, mma_atom_, c_regs_,
                            mlir::ValueRange{a_regs_},
                            mlir::ValueRange{b_regs_}, c_regs_,
                            fly::GemmTraversalOrderAttr(), mlir::Value());
      }
    }
  }

  // The copy whose threads each move the elements that `thread_value_layout`
  // gives them, out of every `rows` x `columns` piece of a tile.
  mlir::Value EmitTiledCopy(mlir::Type thread_value_layout, int64_t rows,
                            int64_t columns) {
    mlir::Value layout = Static(thread_value_layout);
    mlir::Value pieces = Pieces(rows, columns);
    return fly::MakeTiledCopyOp::create(b_, loc_, copy_atom_, layout, pieces);
  }

  // Copies this thread's share of `tile` into `registers`.
  void EmitLoad(mlir::Value tiled_copy, mlir::Value tile,
                mlir::Value registers) {
    mlir::Value from = fly::TiledCopyPartitionSrcOp::create(
        b_, loc_, tiled_copy, tile, thread_);
    mlir::Value to =
        fly::TiledCopyRetileOp::create(b_, loc_, tiled_copy, registers);
    fly::CopyOp::create(b_, loc_, copy_atom_, from, to, mlir::Value());
  }

  // Returns the tile that `op` reads or writes, as a matrix whose dimension i
  // is dimension `dims[i]` of the buffer.
  mlir::Value EmitTile(xtile::TiledBufferInterface op,
                       std::array<int, 2> dims) {
    mlir::Location loc = op->getLoc();
    // The buffer is row-major, so element (i, j) is at i * columns + j.
    mlir::Value row_start = mlir::arith::MulIOp::create(
        b_, loc, mapping_.lookup(op.getOffsets()[0]),
        mlir::arith::ConstantIndexOp::create(
            b_, loc, op.getBuffer().getType().getDimSize(1)));
    mlir::Value start = mlir::arith::AddIOp::create(
        b_, loc, row_start, mapping_.lookup(op.getOffsets()[1]));
    // 64 bits, because a buffer may hold more than 2^31 elements.
    mlir::Value offset = fly::MakeIntTupleOp::create(
        b_, loc,
        fly::IntTupleType::get(
            fly::IntTupleAttr::getLeafDynamic(context_, /*width=*/64)),
        mlir::ValueRange{
            mlir::arith::IndexCastOp::create(b_, loc, b_.getI64Type(), start)});
    mlir::Value first = fly::AddOffsetOp::create(b_, loc, Buffer(op), offset);
    return fly::MakeViewOp::create(b_, loc, first,
                                   Static(TileLayout(op, dims)));
  }

  // Returns the tile of `op`'s shape at the start of the buffer.
  mlir::Value FirstTile(xtile::TiledBufferInterface op,
                        std::array<int, 2> dims) {
    return fly::MakeViewOp::create(b_, loc_, Buffer(op),
                                   Static(TileLayout(op, dims)));
  }

  // The kernel argument that points to the buffer of `op`.
  mlir::Value Buffer(xtile::TiledBufferInterface op) {
    mlir::Value buffer = op.getBuffer();
    return mapping_.lookup(buffer);
  }

  // The layout of a tile of `op` whose dimension i is dimension `dims[i]` of
  // the buffer: its sizes, and how far apart neighbours are in the buffer.
  fly::LayoutType TileLayout(xtile::TiledBufferInterface op,
                             std::array<int, 2> dims) {
    const int64_t strides[] = {op.getBuffer().getType().getDimSize(1), 1};
    llvm::ArrayRef<int64_t> tile = op.getFullTileShape();
    return fly::LayoutType::get(Ints({tile[dims[0]], tile[dims[1]]}),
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

  mlir::Value thread_;
  mlir::Value mma_atom_;
  mlir::Value copy_atom_;
  mlir::Value copy_a_;
  mlir::Value copy_b_;
  mlir::Value copy_c_;
  mlir::Value a_regs_;
  mlir::Value b_regs_;
  mlir::Value c_regs_;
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
    std::vector<GemmRecipe> recipes;
    for (xtile::EntryFuncOp entry : module.getOps<xtile::EntryFuncOp>()) {
      GemmRecipe recipe;
      recipe.entry = entry;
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
