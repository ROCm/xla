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
#include <cstdint>
#include <limits>
#include <optional>
#include <string>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/strings/str_cat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/LLVMIR/LLVMArithOps.h"
#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMCallOps.h"
#include "mlir/Dialect/LLVMIR/LLVMConstantOps.h"
#include "mlir/Dialect/LLVMIR/LLVMIntegerIntrinsicOps.h"
#include "mlir/Dialect/LLVMIR/LLVMMemoryOps.h"
#include "mlir/Dialect/LLVMIR/LLVMModuleOps.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/NVVMIndexSRegOps.h"
#include "mlir/Dialect/LLVMIR/NVVMSyncOps.h"
#include "mlir/Dialect/LLVMIR/ROCDLIndexOps.h"
#include "mlir/Dialect/LLVMIR/ROCDLSyncOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Pass/Pass.h"  // IWYU pragma: keep
#include "mlir/Support/LLVM.h"
#include "xla/backends/gpu/codegen/emitters/transforms/passes.h"  // IWYU pragma: keep
#include "xla/util.h"

namespace xla {
namespace gpu {

#define GEN_PASS_DEF_VIRTUALIZESUBKERNELPASS
#include "xla/backends/gpu/codegen/emitters/transforms/passes.h.inc"

namespace {

constexpr llvm::StringRef kGlobalSmemName = "global_smem";
constexpr int64_t kSharedMemoryAlignment = 16;
constexpr unsigned kSharedMemoryAddrSpace = 3;

void EnsureExternalGlobalSmem(mlir::ModuleOp module) {
  if (auto existing =
          module.lookupSymbol<mlir::LLVM::GlobalOp>(kGlobalSmemName)) {
    existing.setAlignment(kSharedMemoryAlignment);
    return;
  }
  mlir::ImplicitLocOpBuilder b(module.getLoc(), module.getContext());
  b.setInsertionPointToStart(module.getBody());
  auto array_ty = mlir::LLVM::LLVMArrayType::get(b.getI8Type(), 0);
  mlir::LLVM::GlobalOp::create(b, array_ty, /*isConstant=*/false,
                               mlir::LLVM::Linkage::External,
                               std::string(kGlobalSmemName), mlir::Attribute{},
                               /*alignment=*/kSharedMemoryAlignment,
                               /*addrSpace=*/kSharedMemoryAddrSpace);
}

int64_t PackSubKernelSharedMemory(mlir::ModuleOp sub_module) {
  llvm::SmallVector<mlir::LLVM::GlobalOp> shmem_globals;
  for (auto global : sub_module.getOps<mlir::LLVM::GlobalOp>()) {
    if (global.getAddrSpace() == kSharedMemoryAddrSpace &&
        global.getLinkage() != mlir::LLVM::Linkage::External &&
        global.getSymName() != kGlobalSmemName) {
      shmem_globals.push_back(global);
    }
  }
  if (shmem_globals.empty()) {
    return 0;
  }

  EnsureExternalGlobalSmem(sub_module);

  mlir::DataLayout data_layout(sub_module);

  absl::flat_hash_map<std::string, int64_t> global_offsets;
  int64_t total_bytes = 0;
  for (mlir::LLVM::GlobalOp global : shmem_globals) {
    total_bytes = RoundUpTo<int64_t>(total_bytes, kSharedMemoryAlignment);
    global_offsets[global.getSymName().str()] = total_bytes;
    int64_t size_bytes = static_cast<int64_t>(
        data_layout.getTypeSize(global.getGlobalType()).getFixedValue());
    total_bytes += size_bytes;
  }
  total_bytes = RoundUpTo<int64_t>(total_bytes, kSharedMemoryAlignment);

  llvm::SmallVector<mlir::LLVM::AddressOfOp> addr_ops;
  sub_module.walk([&](mlir::LLVM::AddressOfOp addr_op) {
    if (global_offsets.contains(addr_op.getGlobalName().str())) {
      addr_ops.push_back(addr_op);
    }
  });

  for (mlir::LLVM::AddressOfOp addr_op : addr_ops) {
    int64_t byte_offset = global_offsets.at(addr_op.getGlobalName().str());
    mlir::ImplicitLocOpBuilder b(addr_op.getLoc(), addr_op);
    mlir::Type ptr_3_ty = addr_op.getRes().getType();
    auto base = mlir::LLVM::AddressOfOp::create(b, ptr_3_ty, kGlobalSmemName);
    mlir::Value replacement = base.getResult();
    if (byte_offset > 0) {
      auto gep =
          mlir::LLVM::GEPOp::create(b, ptr_3_ty, b.getI8Type(), base,
                                    llvm::SmallVector<mlir::LLVM::GEPArg>{
                                        static_cast<int32_t>(byte_offset)});
      replacement = gep.getResult();
    }
    addr_op.replaceAllUsesWith(replacement);
    addr_op.erase();
  }

  for (mlir::LLVM::GlobalOp global : shmem_globals) {
    global.erase();
  }

  return total_bytes;
}

void ReplaceAllAndErase(mlir::ImplicitLocOpBuilder& b,
                        llvm::ArrayRef<mlir::Operation*> ops, mlir::Value val) {
  for (mlir::Operation* op : ops) {
    if (b.getInsertionPoint() == op->getIterator()) {
      b.setInsertionPointAfter(op);
    }
    op->replaceAllUsesWith(mlir::ValueRange{val});
    op->erase();
  }
}

mlir::Value CreateI32Const(mlir::ImplicitLocOpBuilder& b, int64_t val) {
  return mlir::LLVM::ConstantOp::create(
      b, b.getI32Type(), b.getI32IntegerAttr(static_cast<int32_t>(val)));
}

// A read of a hardware ID or dimension along `axis` (0, 1, 2 for x, y, z).
struct HardwareRead {
  bool is_dim;
  int axis;
};

using HardwareReadClassifier =
    llvm::function_ref<std::optional<HardwareRead>(mlir::Operation*)>;

template <typename IdXOp, typename IdYOp, typename IdZOp, typename DimXOp,
          typename DimYOp, typename DimZOp>
std::optional<HardwareRead> ClassifyNvvmRead(mlir::Operation* op) {
  if (mlir::isa<IdXOp>(op)) return HardwareRead{false, 0};
  if (mlir::isa<IdYOp>(op)) return HardwareRead{false, 1};
  if (mlir::isa<IdZOp>(op)) return HardwareRead{false, 2};
  if (mlir::isa<DimXOp>(op)) return HardwareRead{true, 0};
  if (mlir::isa<DimYOp>(op)) return HardwareRead{true, 1};
  if (mlir::isa<DimZOp>(op)) return HardwareRead{true, 2};
  return std::nullopt;
}

// ROCDL has ID ops but no dimension ops: `gpu.block_dim` / `gpu.grid_dim`
// lower to calls of `__ockl_get_local_size` / `__ockl_get_num_groups` with the
// axis as a constant argument.
template <typename IdXOp, typename IdYOp, typename IdZOp>
std::optional<HardwareRead> ClassifyRocdlRead(mlir::Operation* op,
                                              llvm::StringRef dim_callee) {
  if (mlir::isa<IdXOp>(op)) return HardwareRead{false, 0};
  if (mlir::isa<IdYOp>(op)) return HardwareRead{false, 1};
  if (mlir::isa<IdZOp>(op)) return HardwareRead{false, 2};
  auto call = mlir::dyn_cast<mlir::LLVM::CallOp>(op);
  if (call == nullptr || call.getCallee() != dim_callee ||
      call.getNumOperands() != 1) {
    return std::nullopt;
  }
  llvm::APInt axis;
  if (!mlir::matchPattern(call.getOperand(0), mlir::m_ConstantInt(&axis)) ||
      axis.getZExtValue() > 2) {
    return std::nullopt;
  }
  return HardwareRead{true, static_cast<int>(axis.getZExtValue())};
}

// Replaces the reads that `classify` recognizes with virtual ones: dimensions
// with constants, IDs with `make_linear_id()` delinearized over the dims.
mlir::LogicalResult VirtualizeIds(
    mlir::LLVM::LLVMFuncOp func, mlir::ImplicitLocOpBuilder& b,
    HardwareReadClassifier classify, int64_t dim_x, int64_t dim_y,
    int64_t dim_z, bool allow_nested_id_x,
    llvm::function_ref<mlir::Value()> make_linear_id) {
  std::array<llvm::SmallVector<mlir::Operation*>, 3> id_ops;
  std::array<llvm::SmallVector<mlir::Operation*>, 3> dim_ops;
  auto module = func->getParentOfType<mlir::ModuleOp>();
  mlir::WalkResult walk_res = module.walk([&](mlir::Operation* op) {
    std::optional<HardwareRead> read = classify(op);
    if (!read.has_value()) {
      return mlir::WalkResult::advance();
    }
    if (op->getParentOfType<mlir::LLVM::LLVMFuncOp>() != func) {
      // Nested sub-kernels (e.g. phases of a `PhasedBlockClusterFusion`) have
      // already been virtualized and may contain 1D thread ID x reads, which
      // remain valid when the outer sub-kernel is also 1D in threads.
      if (allow_nested_id_x && !read->is_dim && read->axis == 0 && dim_y == 1 &&
          dim_z == 1) {
        return mlir::WalkResult::advance();
      }
      op->emitError(
          "Hardware ID and dimension ops in non-entry functions are not "
          "supported in horizontal fusion.");
      return mlir::WalkResult::interrupt();
    }
    (read->is_dim ? dim_ops : id_ops)[read->axis].push_back(op);
    return mlir::WalkResult::advance();
  });
  if (walk_res.wasInterrupted()) {
    return mlir::failure();
  }
  if (absl::c_all_of(id_ops, [](const auto& ops) { return ops.empty(); }) &&
      absl::c_all_of(dim_ops, [](const auto& ops) { return ops.empty(); })) {
    return mlir::success();
  }

  mlir::Value dim_x_const = CreateI32Const(b, dim_x);
  mlir::Value dim_y_const = CreateI32Const(b, dim_y);
  mlir::Value dim_z_const = CreateI32Const(b, dim_z);
  const int64_t dims[3] = {dim_x, dim_y, dim_z};
  const mlir::Value dim_consts[3] = {dim_x_const, dim_y_const, dim_z_const};
  for (int axis = 0; axis < 3; ++axis) {
    for (mlir::Operation* op : dim_ops[axis]) {
      // `__ockl_*` calls return i64, NVVM dimension reads i32.
      mlir::Type type = op->getResult(0).getType();
      mlir::Value dim_const = dim_consts[axis];
      if (!type.isInteger(32)) {
        dim_const = mlir::LLVM::ConstantOp::create(
            b, type, b.getIntegerAttr(type, dims[axis]));
      }
      ReplaceAllAndErase(b, {op}, dim_const);
    }
  }

  const auto& [x_ops, y_ops, z_ops] = id_ops;
  if (x_ops.empty() && y_ops.empty() && z_ops.empty()) {
    return mlir::success();
  }

  mlir::Value linear_id = make_linear_id();
  mlir::Value zero = CreateI32Const(b, 0);
  int64_t total_dim = dim_x * dim_y * dim_z;
  if (total_dim <= std::numeric_limits<int32_t>::max()) {
    // Clamping is a runtime no-op (the launcher already guards the sub-kernel),
    // but gives LLVM the tight `[0, total_dim - 1]` range after inlining: for
    // offset block IDs it bounds `ctaid.x - offset` against unsigned wraparound
    // in loop address math, and for partial-CTA thread IDs it narrows `tid.x`
    // below the launcher's wider `!range` metadata.
    linear_id = mlir::LLVM::UMinOp::create(b, linear_id,
                                           CreateI32Const(b, total_dim - 1));
  }
  mlir::Value id_x = linear_id;
  mlir::Value id_y = zero;
  mlir::Value id_z = zero;
  if (dim_y > 1 || dim_z > 1) {
    id_x = mlir::LLVM::URemOp::create(b, linear_id, dim_x_const);
    mlir::Value id_yz = mlir::LLVM::UDivOp::create(b, linear_id, dim_x_const);
    id_y = id_yz;
    if (dim_z > 1) {
      id_y = mlir::LLVM::URemOp::create(b, id_yz, dim_y_const);
      id_z = mlir::LLVM::UDivOp::create(b, id_yz, dim_y_const);
    }
  }
  ReplaceAllAndErase(b, x_ops, id_x);
  ReplaceAllAndErase(b, y_ops, id_y);
  ReplaceAllAndErase(b, z_ops, id_z);
  return mlir::success();
}

mlir::LogicalResult RewritePartialCtaBarriers(mlir::ModuleOp module,
                                              mlir::ImplicitLocOpBuilder& b,
                                              int64_t sub_threads,
                                              int64_t max_threads,
                                              int64_t warp_size) {
  if (sub_threads >= max_threads) {
    return mlir::success();
  }

  llvm::SmallVector<mlir::NVVM::BarrierOp> barrier_ops;
  module.walk([&](mlir::NVVM::BarrierOp bar) {
    if (!bar.getNumberOfThreads()) {
      barrier_ops.push_back(bar);
    }
  });
  bool has_rocdl_barrier = false;
  module.walk([&](mlir::Operation* op) {
    has_rocdl_barrier |=
        mlir::isa<mlir::ROCDL::BarrierOp, mlir::ROCDL::SBarrierOp>(op);
  });
  if (barrier_ops.empty() && !has_rocdl_barrier) {
    return mlir::success();
  }

  // AMDGPU `s_barrier` waits only for the waves of the workgroup that have not
  // ended, and the backend branches waves with an empty exec mask around
  // regions containing a barrier. Waves past `sub_threads` therefore skip the
  // sub-kernel and end, so its barriers need no thread count, as long as it
  // covers whole waves.
  if (warp_size > 0 && sub_threads % warp_size != 0) {
    return module.emitError(absl::StrCat(
        "Sub-kernel uses CTA barriers with ", sub_threads,
        " threads (< max_threads=", max_threads,
        "), which is not a multiple of warp size (", warp_size, ")."));
  }

  mlir::OpBuilder::InsertionGuard guard(b);
  for (mlir::NVVM::BarrierOp bar : barrier_ops) {
    b.setInsertionPoint(bar);
    mlir::Value bar_id = bar.getBarrierId();
    if (!bar_id) {
      bar_id = CreateI32Const(b, 0);
    }
    mlir::Value num_threads_val = CreateI32Const(b, sub_threads);
    mlir::NVVM::BarrierOp::create(b, bar.getLoc(), bar_id, num_threads_val,
                                  b.getBoolAttr(false));
    bar.erase();
  }
  return mlir::success();
}

mlir::LogicalResult StripTrailingScratchArgs(mlir::LLVM::LLVMFuncOp func,
                                             mlir::ImplicitLocOpBuilder& b,
                                             int64_t expected_num_tensor_args) {
  if (expected_num_tensor_args < 0) {
    return mlir::success();
  }
  if (static_cast<int64_t>(func.getNumArguments()) < expected_num_tensor_args) {
    return func.emitError(
        absl::StrCat("Expected at least ", expected_num_tensor_args,
                     " arguments on sub-kernel ", func.getSymName().str(),
                     ", got ", func.getNumArguments()));
  }
  auto num_tensor_args = static_cast<unsigned>(expected_num_tensor_args);
  for (unsigned i = 0; i < num_tensor_args; ++i) {
    if (func.getArgAttr(i, "tt.nv_tma_desc") != nullptr) {
      return func.emitError(
          "Triton sub-kernels with TMA descriptor arguments are not "
          "supported in horizontal fusion.");
    }
  }
  if (func.getNumArguments() <= num_tensor_args) {
    return mlir::success();
  }
  llvm::BitVector args_to_erase(func.getNumArguments(), false);
  for (unsigned idx = num_tensor_args; idx < func.getNumArguments(); ++idx) {
    mlir::BlockArgument scratch_arg = func.getArgument(idx);
    if (!scratch_arg.use_empty()) {
      auto null_ptr = mlir::LLVM::ZeroOp::create(b, scratch_arg.getType());
      scratch_arg.replaceAllUsesWith(null_ptr.getResult());
    }
    args_to_erase.set(idx);
  }
  if (mlir::failed(func.eraseArguments(args_to_erase))) {
    return func.emitError("Failed to erase trailing scratch arguments.");
  }
  return mlir::success();
}

class VirtualizeSubKernelPass
    : public impl::VirtualizeSubKernelPassBase<VirtualizeSubKernelPass> {
 public:
  using impl::VirtualizeSubKernelPassBase<
      VirtualizeSubKernelPass>::VirtualizeSubKernelPassBase;

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();

    if (auto scratch_attr = module->getAttrOfType<mlir::IntegerAttr>(
            "ttg.global_scratch_memory_size");
        scratch_attr && scratch_attr.getInt() > 0) {
      module.emitError(
          "Triton sub-kernels requiring global scratch memory are not "
          "supported in horizontal fusion.");
      signalPassFailure();
      return;
    }

    auto func =
        module.lookupSymbol<mlir::LLVM::LLVMFuncOp>(entry_function_name_);
    if (func == nullptr || func.isExternal()) {
      module.emitError(absl::StrCat("Sub-kernel entry function '",
                                    entry_function_name_, "' not found."));
      signalPassFailure();
      return;
    }

    mlir::Block& entry_block = func.getBody().front();
    mlir::ImplicitLocOpBuilder b(func.getLoc(), &getContext());
    b.setInsertionPointToStart(&entry_block);

    // 1. Strip trailing scratch pointer arguments when requested.
    if (mlir::failed(
            StripTrailingScratchArgs(func, b, expected_num_tensor_args_))) {
      signalPassFailure();
      return;
    }

    // 2. Append `%rel_bid_i32 : i32` parameter to `func`.
    mlir::Value rel_bid_i32 =
        entry_block.addArgument(b.getI32Type(), b.getLoc());
    llvm::SmallVector<mlir::Type> new_param_types(
        func.getArgumentTypes().begin(), func.getArgumentTypes().end());
    new_param_types.push_back(b.getI32Type());
    func.setFunctionType(mlir::LLVM::LLVMFunctionType::get(
        func.getFunctionType().getReturnType(), new_param_types,
        /*isVarArg=*/false));
    if (mlir::ArrayAttr arg_attrs = func.getArgAttrsAttr()) {
      llvm::SmallVector<mlir::Attribute> new_arg_attrs(arg_attrs.begin(),
                                                       arg_attrs.end());
      new_arg_attrs.push_back(b.getDictionaryAttr({}));
      func.setArgAttrsAttr(b.getArrayAttr(new_arg_attrs));
    }

    // 3. Virtualize NVVM / ROCDL block IDs and grid dims.
    auto rel_bid = [&] { return rel_bid_i32; };
    if (mlir::failed(VirtualizeIds(
            func, b,
            ClassifyNvvmRead<mlir::NVVM::BlockIdXOp, mlir::NVVM::BlockIdYOp,
                             mlir::NVVM::BlockIdZOp, mlir::NVVM::GridDimXOp,
                             mlir::NVVM::GridDimYOp, mlir::NVVM::GridDimZOp>,
            block_dim_x_, block_dim_y_, block_dim_z_,
            /*allow_nested_id_x=*/false, rel_bid)) ||
        mlir::failed(VirtualizeIds(
            func, b,
            [](mlir::Operation* op) {
              return ClassifyRocdlRead<mlir::ROCDL::BlockIdXOp,
                                       mlir::ROCDL::BlockIdYOp,
                                       mlir::ROCDL::BlockIdZOp>(
                  op, "__ockl_get_num_groups");
            },
            block_dim_x_, block_dim_y_, block_dim_z_,
            /*allow_nested_id_x=*/false, rel_bid))) {
      signalPassFailure();
      return;
    }

    // 4. Virtualize NVVM / ROCDL thread IDs and block dims.
    if (mlir::failed(VirtualizeIds(
            func, b,
            ClassifyNvvmRead<mlir::NVVM::ThreadIdXOp, mlir::NVVM::ThreadIdYOp,
                             mlir::NVVM::ThreadIdZOp, mlir::NVVM::BlockDimXOp,
                             mlir::NVVM::BlockDimYOp, mlir::NVVM::BlockDimZOp>,
            thread_dim_x_, thread_dim_y_, thread_dim_z_,
            /*allow_nested_id_x=*/true,
            [&] {
              return mlir::NVVM::ThreadIdXOp::create(b, b.getI32Type());
            })) ||
        mlir::failed(VirtualizeIds(
            func, b,
            [](mlir::Operation* op) {
              return ClassifyRocdlRead<mlir::ROCDL::ThreadIdXOp,
                                       mlir::ROCDL::ThreadIdYOp,
                                       mlir::ROCDL::ThreadIdZOp>(
                  op, "__ockl_get_local_size");
            },
            thread_dim_x_, thread_dim_y_, thread_dim_z_,
            /*allow_nested_id_x=*/true,
            [&] {
              return mlir::ROCDL::ThreadIdXOp::create(b, b.getI32Type());
            }))) {
      signalPassFailure();
      return;
    }

    // 5. Rewrite partial-CTA barriers when `sub_threads < max_threads_`.
    int64_t sub_threads = thread_dim_x_ * thread_dim_y_ * thread_dim_z_;
    if (mlir::failed(RewritePartialCtaBarriers(module, b, sub_threads,
                                               max_threads_, warp_size_))) {
      signalPassFailure();
      return;
    }

    // 6. Strip PDL wait ops from sub-kernels; the enclosing launcher emits a
    // single unconditional wait at kernel entry so waits do not land inside
    // divergent phase or block guards.
    llvm::SmallVector<mlir::NVVM::GriddepcontrolOp> pdl_waits;
    mlir::WalkResult gdc_walk =
        module.walk([&](mlir::NVVM::GriddepcontrolOp op) {
          if (op.getKind() == mlir::NVVM::GridDepActionKind::wait) {
            pdl_waits.push_back(op);
            return mlir::WalkResult::advance();
          }
          op.emitError(
              "Non-wait nvvm.griddepcontrol ops are not supported in "
              "virtualized sub-kernels.");
          return mlir::WalkResult::interrupt();
        });
    if (gdc_walk.wasInterrupted()) {
      signalPassFailure();
      return;
    }
    for (mlir::NVVM::GriddepcontrolOp op : pdl_waits) {
      op.erase();
    }

    // 7. Pack shared memory globals and record `"xla.shared_memory_bytes"`.
    int64_t packed_bytes = PackSubKernelSharedMemory(module);
    int64_t ttg_shared_bytes = 0;
    if (auto ttg_shared =
            module->getAttrOfType<mlir::IntegerAttr>("ttg.shared")) {
      ttg_shared_bytes = ttg_shared.getInt();
    }
    int64_t existing_shmem_bytes = 0;
    if (auto existing_shmem = module->getAttrOfType<mlir::IntegerAttr>(
            "xla.shared_memory_bytes")) {
      existing_shmem_bytes = existing_shmem.getInt();
    }
    int64_t shmem_bytes =
        std::max({packed_bytes, ttg_shared_bytes, existing_shmem_bytes});
    module->setAttr("xla.shared_memory_bytes",
                    b.getI64IntegerAttr(shmem_bytes));

    func->removeAttr("xla.entry");
    func->removeAttr("nvvm.kernel");
    func->removeAttr("nvvm.maxntid");
    func->removeAttr("nvvm.reqntid");
    func->removeAttr("nvvm.cluster_dim");
    func->removeAttr("rocdl.kernel");
    func->removeAttr("rocdl.flat_work_group_size");
  }
};

}  // namespace
}  // namespace gpu
}  // namespace xla
