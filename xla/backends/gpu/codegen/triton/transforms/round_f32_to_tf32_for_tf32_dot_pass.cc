/* Copyright 2025 The OpenXLA Authors.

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

#include <cstdint>
#include <memory>
#include <utility>

#include "llvm/ADT/APInt.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "xla/backends/gpu/codegen/triton/transforms/passes.h"

namespace mlir::triton::xla {

namespace mt = ::mlir::triton;

#define GEN_PASS_DEF_ROUNDF32TOTF32FORTF32DOTREWRITEPASS
#include "xla/backends/gpu/codegen/triton/transforms/passes.h.inc"

namespace {

// Rounds f32 to the nearest tf32, ties away from zero (as cvt.rna.tf32.f32),
// keeping the result in an f32 container. NaNs are passed through: adding the
// rounding bias to a NaN payload could carry into the sign bit.
Value RoundToTf32WithIntegerOps(PatternRewriter& rewriter, Location loc,
                                Value value) {
  auto f32_type = mlir::cast<RankedTensorType>(value.getType());
  auto i32_type = f32_type.clone(rewriter.getI32Type());
  auto splat = [&](uint32_t pattern) -> Value {
    return arith::ConstantOp::create(
        rewriter, loc,
        DenseElementsAttr::get(i32_type, llvm::APInt(32, pattern)));
  };
  // tf32 keeps the top 10 of the 23 f32 mantissa bits.
  Value bits = mt::BitcastOp::create(rewriter, loc, i32_type, value);
  Value biased = arith::AddIOp::create(rewriter, loc, bits, splat(0x1000));
  Value masked = arith::AndIOp::create(rewriter, loc, biased, splat(0xFFFFE000));
  Value rounded = mt::BitcastOp::create(rewriter, loc, f32_type, masked);
  Value is_nan = arith::CmpFOp::create(rewriter, loc, arith::CmpFPredicate::UNO,
                                       value, value);
  return arith::SelectOp::create(rewriter, loc, is_nan, value, rounded);
}

class Tf32DotPattern : public OpRewritePattern<mt::DotOp> {
 public:
  Tf32DotPattern(MLIRContext* context, bool use_inline_ptx)
      : OpRewritePattern<mt::DotOp>(context), use_inline_ptx_(use_inline_ptx) {}

  mlir::LogicalResult matchAndRewrite(
      mt::DotOp op, PatternRewriter& rewriter) const override {
    constexpr auto tf32_args_rounded = "tf32_arguments_rounded";
    if (op.getInputPrecision() != mt::InputPrecision::TF32) {
      return failure();
    }
    if (!op.getA().getType().getElementType().isF32()) {
      return failure();
    }
    if (!op.getB().getType().getElementType().isF32()) {
      return failure();
    }
    if (op->hasAttr(tf32_args_rounded) ||
        op->hasAttr(kTf32TruncationAllowedAttr)) {
      return failure();
    }

    auto f32ToTF32 = [&](Value value) -> Value {
      if (!use_inline_ptx_) {
        return RoundToTf32WithIntegerOps(rewriter, op.getLoc(), value);
      }
      return ElementwiseInlineAsmOp::create(
                 rewriter, op.getLoc(), value.getType(),
                 "cvt.rna.tf32.f32 $0, $1;", "=r,r",
                 /*isPure=*/true, /*pack=*/1, ArrayRef<Value>{value})
          ->getResult(0);
    };
    auto lhs = f32ToTF32(op.getA());
    auto rhs = f32ToTF32(op.getB());
    auto dot = rewriter.replaceOpWithNewOp<mt::DotOp>(
        op, op.getC().getType(), lhs, rhs, op.getC(), mt::InputPrecision::TF32,
        /*maxNumImpreciseAcc=*/0);
    dot->setAttr(tf32_args_rounded, rewriter.getUnitAttr());

    return success();
  }

 private:
  bool use_inline_ptx_;
};

struct RoundF32ToTF32ForTf32DotRewritePass
    : public impl::RoundF32ToTF32ForTf32DotRewritePassBase<
          RoundF32ToTF32ForTf32DotRewritePass> {
  using Base::Base;

  void runOnOperation() override {
    auto module = getOperation();
    RewritePatternSet patterns(
        &getContext(),
        std::make_unique<Tf32DotPattern>(&getContext(), use_inline_ptx_));
    if (failed(applyPatternsGreedily(module, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

}  // namespace

}  // namespace mlir::triton::xla
