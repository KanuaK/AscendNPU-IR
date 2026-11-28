//===- FP8Cast.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Conversion/ToHIVM/DeviceMapping.h"
#include "bishengir/Conversion/ToHIVM/Utils.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Transforms/DialectConversion.h"

using namespace mlir;

namespace {
bool isDeviceFP8Cast(Operation *op) {
  if (!isa<arith::TruncFOp, arith::ExtFOp>(op))
    return false;
  Type input = op->getOperand(0).getType();
  if (!isa<FloatType, RankedTensorType>(input) ||
      hacc::utils::isHost(op->getParentOfType<func::FuncOp>()))
    return false;
  auto isFP8 = [](Type type) {
    return isa<Float8E4M3FNType, Float8E5M2Type>(getElementTypeOrSelf(type));
  };
  return isFP8(input) || isFP8(op->getResult(0).getType());
}

// Keep the conversion available to VF formation. A scalar fptrunc can return
// zero on 950 even if its result is subsequently broadcast across a register.
LogicalResult lowerFP8Cast(Operation *root, Operation *cast, Value input,
                           Value dest, PatternRewriter &rewriter) {
  Type src = getElementTypeOrSelf(input.getType());
  Type dst = getElementTypeOrSelf(cast->getResult(0).getType());
  Type wide = isa<arith::TruncFOp>(cast) ? src : dst;
  if (!wide.isF32() && !wide.isF16() && !wide.isBF16())
    return cast->emitOpError(
        "device FP8 conversion requires an f32, f16 or bf16 peer");
  if (auto trunc = dyn_cast<arith::TruncFOp>(cast))
    if (auto rounding = trunc.getRoundingmodeAttr();
        rounding && rounding.getValue() != arith::RoundingMode::to_nearest_even)
      return cast->emitOpError(
          "device FP8 conversion requires round-to-nearest-even");

  Location loc = root->getLoc();
  auto resultType = dyn_cast<RankedTensorType>(root->getResult(0).getType());
  bool singleLane = !resultType || resultType.getRank() == 0;
  if (singleLane) {
    if (isa<RankedTensorType>(input.getType()))
      input = rewriter.create<tensor::ExtractOp>(loc, input, ValueRange{});
    input = rewriter.create<tensor::FromElementsOp>(
        loc, RankedTensorType::get({1}, src), input);
    dest = rewriter.create<tensor::EmptyOp>(loc, ArrayRef<int64_t>{1}, dst);
  } else if (!dest) {
    dest = rewriter.create<tensor::EmptyOp>(
        loc, tensor::getMixedSizes(rewriter, loc, input), dst,
        resultType.getEncoding());
  }

  auto round =
      hivm::RoundModeAttr::get(root->getContext(), hivm::RoundMode::RINT);
  auto module = root->getParentOfType<ModuleOp>();
  // The f16/bf16 <-> FP8 instructions were introduced in 960. Widening
  // through f32 is exact in both directions because one side is FP8.
  if (!wide.isF32() && (!module || !hacc::utils::isAscend960(module)))
    input = hivm::castTo(rewriter, loc, input, round, rewriter.getF32Type())
                ->getResult(0);
  Value converted =
      rewriter
          .create<hivm::VCastOp>(loc, TypeRange{dest.getType()}, input, dest,
                                 round, hivm::TypeFnAttr{})
          ->getResult(0);
  if (singleLane) {
    Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    converted =
        rewriter.create<tensor::ExtractOp>(loc, converted, ValueRange{zero});
    if (resultType)
      converted =
          rewriter.create<tensor::FromElementsOp>(loc, resultType, converted);
  }
  rewriter.replaceOp(root, converted);
  return success();
}

template <typename CastOp> struct ConvertFP8 : OpRewritePattern<CastOp> {
  using OpRewritePattern<CastOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(CastOp op,
                                PatternRewriter &rewriter) const override {
    if (!isDeviceFP8Cast(op))
      return failure();
    return lowerFP8Cast(op, op, op.getIn(), {}, rewriter);
  }
};

// Standard tensor import expresses an elementwise truncf/extf as an identity
// generic. Map the entire tensor before the general scalar loop fallback.
struct ConvertElementwiseFP8 : OpRewritePattern<linalg::GenericOp> {
  explicit ConvertElementwiseFP8(MLIRContext *ctx)
      : OpRewritePattern<linalg::GenericOp>(ctx, /*benefit=*/2) {}
  LogicalResult matchAndRewrite(linalg::GenericOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics() || op.getNumDpsInputs() != 1 ||
        op.getNumDpsInits() != 1 ||
        op.getNumParallelLoops() != op.getNumLoops() ||
        !llvm::all_of(op.getIndexingMapsArray(),
                      [](AffineMap map) { return map.isIdentity(); }) ||
        failed(bishengir::to_hivm::rejectForeignNumericAttrs(op, rewriter)))
      return failure();
    Block &body = op.getRegion().front();
    if (!llvm::hasSingleElement(body.without_terminator()))
      return failure();
    Operation *cast = &body.front();
    auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
    if (!isDeviceFP8Cast(cast) || cast->getOperand(0) != body.getArgument(0) ||
        !yield || yield.getValues().size() != 1 ||
        yield.getValues().front() != cast->getResult(0))
      return failure();
    return lowerFP8Cast(op, cast, op.getDpsInputs().front(),
                        op.getDpsInits().front(), rewriter);
  }
};
} // namespace

void bishengir::to_hivm::populateFP8CastPatterns(RewritePatternSet &patterns,
                                                 ConversionTarget &target) {
  target.addDynamicallyLegalOp<arith::TruncFOp, arith::ExtFOp>(
      [](Operation *op) {
        return !isDeviceFP8Cast(op) || op->getParentOfType<linalg::LinalgOp>();
      });
  patterns.add<ConvertFP8<arith::TruncFOp>, ConvertFP8<arith::ExtFOp>,
               ConvertElementwiseFP8>(patterns.getContext());
}
