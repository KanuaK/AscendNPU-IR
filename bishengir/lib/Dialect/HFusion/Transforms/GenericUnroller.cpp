//===--------- GenericUnroller.cpp - Handle non-vectorizeable reduce ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HIVM/TransformOps/GenericUnroller.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HFusion/Transforms/Passes.h"
#include "bishengir/Dialect/HFusion/Transforms/Transforms.h"
#include "bishengir/Dialect/HFusion/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Transform/IR/TransformDialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/SmallVector.h"

#include <functional>

namespace mlir {
#define GEN_PASS_DEF_GENERICUNROLLER
#include "bishengir/Dialect/HFusion/Transforms/Passes.h.inc"

static Value createMinMaxCmp(OpBuilder &builder, Location loc, Value lhs,
                             Value rhs, bool max, bool unsignedCmp) {
  auto elementType = lhs.getType();
  if (isa<FloatType>(elementType)) {
    auto pred = max ? arith::CmpFPredicate::OGT : arith::CmpFPredicate::OLT;
    return builder.create<arith::CmpFOp>(loc, pred, lhs, rhs);
  }
  arith::CmpIPredicate pred;
  if (unsignedCmp) {
    pred = max ? arith::CmpIPredicate::ugt : arith::CmpIPredicate::ult;
  } else {
    pred = max ? arith::CmpIPredicate::sgt : arith::CmpIPredicate::slt;
  }
  return builder.create<arith::CmpIOp>(loc, pred, lhs, rhs);
}

static SmallVector<Value, 2> buildNest2(
    OpBuilder &builder, Location loc, ValueRange inits, ArrayRef<Value> dims,
    function_ref<SmallVector<Value, 2>(OpBuilder &, ValueRange, ValueRange)>
        leaf) {
  auto rank = static_cast<int64_t>(dims.size());
  SmallVector<Value, 4> ivs;

  Value c0 = builder.create<arith::ConstantIndexOp>(loc, 0);
  Value c1 = builder.create<arith::ConstantIndexOp>(loc, 1);

  std::function<SmallVector<Value, 2>(OpBuilder &, int64_t, ValueRange)> rec =
      [&ivs, &rec, rank, leaf, loc, c0, dims, c1](OpBuilder &builder, int64_t i,
                                                  ValueRange accs) {
        if (i == rank) {
          return leaf(builder, accs, ivs);
        }

        auto forOp = builder.create<scf::ForOp>(
            loc, c0, dims[i], c1, accs,
            [&ivs, &rec, i](OpBuilder &builder, Location loc, Value iv,
                            ValueRange iterArgs) {
              ivs.push_back(iv);
              SmallVector<Value, 2> inner = rec(builder, i + 1, iterArgs);
              ivs.pop_back();
              builder.create<scf::YieldOp>(loc, inner);
            });

        SmallVector<Value, 2> res;
        res.append(forOp.getResults().begin(), forOp.getResults().end());
        return res;
      };

  return rec(builder, 0, inits);
}

static LogicalResult lowerReduceWithIndex(PatternRewriter &rewriter,
                                          hfusion::ReduceWithIndexOp op,
                                          unsigned dim, bool max,
                                          bool unsignedCmp) {
  Value values = op.getDpsInputOperand(0)->get();
  Value idxs = op.getDpsInputOperand(1)->get();
  Value initValues = op.getDpsInitOperand(0)->get();
  Value initIdxs = op.getDpsInitOperand(1)->get();
  auto inputRank = cast<RankedTensorType>(values.getType()).getRank();

  assert(inputRank >= 1);
  Location loc = op.getLoc();

  auto outValType = cast<RankedTensorType>(initValues.getType());
  assert(dim < static_cast<unsigned>(inputRank));
  auto outRank = outValType.getRank();

  SmallVector<Value, 4> outDims;
  outDims.reserve(outRank);
  for (int64_t i = 0; i < outRank; i++) {
    outDims.push_back(rewriter.createOrFold<tensor::DimOp>(loc, initValues, i));
  }

  Value reduceSize = rewriter.createOrFold<tensor::DimOp>(loc, values, dim);
  Value c0 = rewriter.create<arith::ConstantIndexOp>(loc, 0);
  Value c1 = rewriter.create<arith::ConstantIndexOp>(loc, 1);

  auto makeInputIdxs = [inputRank, dim](ValueRange outIvs, Value reduceIv) {
    SmallVector<Value, 4> idxs;
    idxs.reserve(inputRank);
    for (int64_t d = 0; d < inputRank; d++) {
      if (static_cast<unsigned>(d) == dim) {
        idxs.push_back(reduceIv);
      } else {
        auto outPos = (d < static_cast<int64_t>(dim)) ? d : (d - 1);
        idxs.push_back(outIvs[outPos]);
      }
    }
    return idxs;
  };

  auto leafOuter = [makeInputIdxs, c0, loc, values, idxs, c1, reduceSize, max,
                    unsignedCmp](OpBuilder &builder, ValueRange accs,
                                 ValueRange outIvs) -> SmallVector<Value, 2> {
    assert(accs.size() == 2);
    Value acc = accs[0];
    Value accIdxs = accs[1];

    auto in0 = makeInputIdxs(outIvs, c0);
    Value first = builder.create<tensor::ExtractOp>(loc, values, in0);
    Value firstIdx = builder.create<tensor::ExtractOp>(loc, idxs, in0);

    auto leaf = builder.create<scf::ForOp>(
        loc, c1, reduceSize, c1, ValueRange{first, firstIdx},
        [makeInputIdxs, outIvs, values, max, idxs, unsignedCmp](
            OpBuilder &builder, Location loc, Value iv, ValueRange iterArgs) {
          Value cur = iterArgs[0];
          Value curIdx = iterArgs[1];

          SmallVector<Value, 4> inIdxs = makeInputIdxs(outIvs, iv);
          Value in = builder.create<tensor::ExtractOp>(loc, values, inIdxs);
          Value inIdx = builder.create<tensor::ExtractOp>(loc, idxs, inIdxs);

          Value join = createMinMaxCmp(builder, loc, in, cur, max, unsignedCmp);

          Value next = builder.create<arith::SelectOp>(loc, join, in, cur);
          Value nextIdx =
              builder.create<arith::SelectOp>(loc, join, inIdx, curIdx);

          builder.create<scf::YieldOp>(loc, ValueRange{next, nextIdx});
        });

    Value val = leaf.getResult(0);
    Value idx = leaf.getResult(1);

    Value out = builder.create<tensor::InsertOp>(loc, val, acc, outIvs);
    Value outIdxs = builder.create<tensor::InsertOp>(loc, idx, accIdxs, outIvs);
    return {out, outIdxs};
  };

  SmallVector<Value, 2> res = buildNest2(
      rewriter, loc, ValueRange{initValues, initIdxs}, outDims, leafOuter);
  rewriter.replaceOp(op, ValueRange{res[0], res[1]});
  return success();
}

struct HandleReduceWithIndexOpPattern
    : public OpRewritePattern<hfusion::ReduceWithIndexOp> {
  using OpRewritePattern<hfusion::ReduceWithIndexOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ReduceWithIndexOp op,
                                PatternRewriter &rewriter) const override {
    if (!op->hasAttrOfType<BoolAttr>("unsigned_src")) {
      return failure();
    }
    bool unsignedCmp = op->getAttrOfType<BoolAttr>("unsigned_src").getValue();
    auto moduleOp = op->getParentOfType<ModuleOp>();
    if (moduleOp && hacc::utils::isRegBasedArch(moduleOp) && !unsignedCmp) {
      return failure();
    }
    // On regbase, defer i1 (bool) value reductions to the regbase normalize
    // pass, which promotes the value to i32 so the reduce keeps a vectorized
    // (vreduce) lowering instead of being scalarized here into per-bit loads.
    if (moduleOp && hacc::utils::isRegBasedArch(moduleOp) && unsignedCmp) {
      if (getElementTypeOrSelf(op->getOperand(0).getType()).isInteger(1))
        return failure();
    }
    SmallVector<unsigned> reduceDims;
    op.getReductionDims(reduceDims);
    assert(reduceDims.size() == 1 &&
           "according to .td spec of ReduceWithIndexOp, only one reduce dim is "
           "supported");
    auto dim = reduceDims.front();

    auto kind =
        op->getAttrOfType<hfusion::ReduceWithIndexKindAttr>("reduce_kind")
            .getReduceWithIndexKind();
    return lowerReduceWithIndex(rewriter, op, dim,
                                kind == hfusion::ReduceWithIndexKind::MAX,
                                unsignedCmp);
  }
};

struct GenericUnroller final
    : public impl::GenericUnrollerBase<GenericUnroller> {
  void runOnOperation() override {
    auto *ctx = &getContext();
    RewritePatternSet patterns{ctx};
    hivm::populateGenericUnrollerPatterns(patterns, onlyScalarizeTagged);
    patterns.add<HandleReduceWithIndexOpPattern>(ctx);

    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

std::unique_ptr<Pass> mlir::hfusion::createGenericUnrollerPass() {
  return std::make_unique<GenericUnroller>();
}

} // namespace mlir
