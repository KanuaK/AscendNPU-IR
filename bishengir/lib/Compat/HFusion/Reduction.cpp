//===- Reduction.cpp - Compat HFusion to HIVM reduction ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Compat/HFusion/DeviceMapping.h"
#include "bishengir/Conversion/ToHIVM/Utils.h"

#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/PatternMatch.h"

using namespace mlir;
using namespace bishengir::to_hivm;

namespace {

FailureOr<hivm::ReduceOperation>
getReduceWithIndexOpKind(hfusion::ReduceWithIndexOp reduceOp,
                         PatternRewriter &rewriter) {
  auto reduceKind = reduceOp.getReduceKindAttr().getReduceWithIndexKind();
  bool tieBreakLeft = reduceOp.getTieBreakLeftAttr().getValue();
  if (reduceKind == hfusion::ReduceWithIndexKind::MAX) {
    return tieBreakLeft ? hivm::ReduceOperation::max_with_index_left
                        : hivm::ReduceOperation::max_with_index_right;
  }
  if (reduceKind == hfusion::ReduceWithIndexKind::MIN) {
    return tieBreakLeft ? hivm::ReduceOperation::min_with_index_left
                        : hivm::ReduceOperation::min_with_index_right;
  }
  return rewriter.notifyMatchFailure(
      reduceOp, "unsupported hfusion.reduce_with_index kind");
}

struct HFusionReduceWithIndexOpToHIVM
    : public OpRewritePattern<hfusion::ReduceWithIndexOp> {
  HFusionReduceWithIndexOpToHIVM(MLIRContext *ctx, bool registerBased)
      : OpRewritePattern<hfusion::ReduceWithIndexOp>(ctx),
        registerBased(registerBased) {}

  LogicalResult matchAndRewrite(hfusion::ReduceWithIndexOp reduceOp,
                                PatternRewriter &rewriter) const override {
    auto inputs = reduceOp.getInputs();
    auto inits = reduceOp.getInits();
    if (inputs.empty() || inputs.size() > 2 || inits.size() != 2) {
      return rewriter.notifyMatchFailure(
          reduceOp, "hfusion.reduce_with_index expects 1 or 2 inputs and 2 "
                    "inits");
    }

    const bool hasPureTensor = reduceOp.hasPureTensorSemantics();
    const bool hasPureBuffer = reduceOp.hasPureBufferSemantics();
    if (!hasPureTensor && !hasPureBuffer) {
      return rewriter.notifyMatchFailure(
          reduceOp, "hfusion.reduce_with_index requires pure tensor or buffer "
                    "semantics");
    }

    FailureOr<hivm::ReduceOperation> reduceKind =
        getReduceWithIndexOpKind(reduceOp, rewriter);
    if (failed(reduceKind))
      return failure();

    auto *ctx = rewriter.getContext();
    auto targetExpandShapeType = cast<ShapedType>(inputs[0].getType());
    SmallVector<Value> expandShapeOps;
    SmallVector<Type> resTypeVec;
    for (Value init : inits) {
      Value expanded = createExpandShapeOp(
          rewriter, reduceOp.getLoc(), init, reduceOp.getDimensions(),
          targetExpandShapeType, hasPureBuffer);
      expandShapeOps.push_back(expanded);
      if (hasPureTensor)
        resTypeVec.push_back(expanded.getType());
    }

    Value indices = (inputs.size() > 1) ? inputs[1] : Value{};
    auto reduceOpAttr = hivm::ReduceOpAttr::get(ctx, *reduceKind);
    hivm::VReduceOp hivmOp =
        registerBased
            ? rewriter.create<hivm::VReduceOp>(
                  reduceOp.getLoc(), TypeRange(resTypeVec), inputs[0],
                  ValueRange(expandShapeOps), reduceOpAttr,
                  reduceOp.getUnsignedSrcAttr(), reduceOp.getTieBreakLeftAttr(),
                  reduceOp.getDimensionsAttr())
            : rewriter.create<hivm::VReduceOp>(
                  reduceOp.getLoc(), TypeRange(resTypeVec), inputs[0],
                  ValueRange(expandShapeOps), reduceOpAttr,
                  reduceOp.getDimensionsAttr(), indices);

    if (registerBased && reduceOp->hasAttr("already_initialize_init")) {
      hivmOp->setDiscardableAttr("already_initialize_init", UnitAttr::get(ctx));
    }

    Value firstCollapseSrc =
        hasPureTensor ? hivmOp.getResult()[0] : hivmOp.getDstValue();
    int64_t outRank = cast<ShapedType>(inits[0].getType()).getRank();
    if (outRank != 0)
      outRank = cast<ShapedType>(firstCollapseSrc.getType()).getRank();
    auto reassociation = getReAssociation(reduceOp.getDimensions(), outRank);

    SmallVector<Value> collapseShapeOps;
    for (size_t i = 0; i < inits.size(); ++i) {
      Value collapseSrc =
          hasPureTensor ? hivmOp.getResult()[i] : hivmOp.getDst()[i];
      collapseShapeOps.push_back(createCollapseShapeOp(
          rewriter, reduceOp.getLoc(), collapseSrc, inits[i].getType(),
          reassociation, hasPureTensor));
    }

    if (hasPureTensor)
      rewriter.replaceOp(reduceOp, ArrayRef<Value>(collapseShapeOps));
    else
      rewriter.eraseOp(reduceOp);
    return success();
  }

private:
  const bool registerBased;
};

} // namespace

void bishengir::compat::populateHFusionReductionPatterns(
    RewritePatternSet &patterns, DeviceMappingOptions options) {
  patterns.add<HFusionReduceWithIndexOpToHIVM>(patterns.getContext(),
                                               options.registerBased);
}
