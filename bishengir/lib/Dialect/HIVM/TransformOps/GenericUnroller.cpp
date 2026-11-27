//===- GenericUnroller.cpp - HIVM generic reduction scalarizer ------------===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HIVM/TransformOps/GenericUnroller.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/TransformOps/VectorizeTransformOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"

#include <functional>

using namespace mlir;
using namespace mlir::hivm;
using namespace mlir::transform;

namespace {

static Value
buildNest(OpBuilder &builder, Location loc, Value init, ArrayRef<Value> dims,
          function_ref<Value(OpBuilder &, Value, ValueRange)> leaf) {
  auto rank = static_cast<int64_t>(dims.size());
  SmallVector<Value, 4> ivs;

  Value c0 = builder.create<arith::ConstantIndexOp>(loc, 0);
  Value c1 = builder.create<arith::ConstantIndexOp>(loc, 1);

  std::function<Value(OpBuilder &, int64_t, Value)> rec =
      [&leaf, &rank, &ivs, &loc, &c0, &dims, &c1,
       &rec](OpBuilder &builder, int64_t i, Value acc) -> Value {
    if (i == rank)
      return leaf(builder, acc, ivs);

    auto forOp = builder.create<scf::ForOp>(
        loc, c0, dims[i], c1, ValueRange{acc},
        [&ivs, &rec, &i](OpBuilder &builder, Location loc, Value iv,
                         ValueRange iterArgs) {
          ivs.push_back(iv);
          Value inner = rec(builder, i + 1, iterArgs.front());
          ivs.pop_back();
          builder.create<scf::YieldOp>(loc, inner);
        });

    return forOp.getResult(0);
  };

  return rec(builder, 0, init);
}

static bool canLegalizeOpToF32(Operation &op) {
  return isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
             arith::RemFOp, arith::NegFOp, arith::MaximumFOp, arith::MinimumFOp,
             arith::MaxNumFOp, arith::MinNumFOp, arith::CmpFOp,
             arith::SelectOp>(op);
}

static bool canLegalizeRegionToF32(Region &region) {
  auto &body = region.front();
  return llvm::all_of(body.without_terminator(), canLegalizeOpToF32);
}

static Value evalCombiner(OpBuilder &builder, Location loc, Region &region,
                          ValueRange argValues, bool useF32FloatPath) {
  auto &body = region.front();

  assert(body.getNumArguments() == argValues.size());
  assert(body.getNumArguments() == 2);

  auto cloneOriginalBody = [&]() -> Value {
    IRMapping map;
    for (auto [arg, val] : llvm::zip(body.getArguments(), argValues))
      map.map(arg, val);

    for (auto &op : body.without_terminator())
      builder.clone(op, map);

    auto yield = cast<linalg::YieldOp>(body.getTerminator());
    return map.lookup(yield.getValues().front());
  };

  if (!useF32FloatPath)
    return cloneOriginalBody();

  auto getF32Value = [&](Value v) -> Value {
    auto ty = dyn_cast<FloatType>(v.getType());
    if (!ty || ty.isF32())
      return v;
    return builder.create<arith::ExtFOp>(loc, builder.getF32Type(), v);
  };

  IRMapping map;
  for (auto [arg, val] : llvm::zip(body.getArguments(), argValues))
    map.map(arg, getF32Value(val));

  for (auto &op : body.without_terminator()) {
    if (auto add = dyn_cast<arith::AddFOp>(op)) {
      map.map(add.getResult(),
              builder.create<arith::AddFOp>(loc, map.lookup(add.getLhs()),
                                            map.lookup(add.getRhs())));
      continue;
    }
    if (auto sub = dyn_cast<arith::SubFOp>(op)) {
      map.map(sub.getResult(),
              builder.create<arith::SubFOp>(loc, map.lookup(sub.getLhs()),
                                            map.lookup(sub.getRhs())));
      continue;
    }
    if (auto mul = dyn_cast<arith::MulFOp>(op)) {
      map.map(mul.getResult(),
              builder.create<arith::MulFOp>(loc, map.lookup(mul.getLhs()),
                                            map.lookup(mul.getRhs())));
      continue;
    }
    if (auto div = dyn_cast<arith::DivFOp>(op)) {
      map.map(div.getResult(),
              builder.create<arith::DivFOp>(loc, map.lookup(div.getLhs()),
                                            map.lookup(div.getRhs())));
      continue;
    }
    if (auto rem = dyn_cast<arith::RemFOp>(op)) {
      map.map(rem.getResult(),
              builder.create<arith::RemFOp>(loc, map.lookup(rem.getLhs()),
                                            map.lookup(rem.getRhs())));
      continue;
    }
    if (auto neg = dyn_cast<arith::NegFOp>(op)) {
      map.map(neg.getResult(),
              builder.create<arith::NegFOp>(loc, map.lookup(neg.getOperand())));
      continue;
    }
    if (auto maximum = dyn_cast<arith::MaximumFOp>(op)) {
      map.map(maximum.getResult(), builder.create<arith::MaximumFOp>(
                                       loc, map.lookup(maximum.getLhs()),
                                       map.lookup(maximum.getRhs())));
      continue;
    }
    if (auto minimum = dyn_cast<arith::MinimumFOp>(op)) {
      map.map(minimum.getResult(), builder.create<arith::MinimumFOp>(
                                       loc, map.lookup(minimum.getLhs()),
                                       map.lookup(minimum.getRhs())));
      continue;
    }
    if (auto maxnum = dyn_cast<arith::MaxNumFOp>(op)) {
      map.map(maxnum.getResult(),
              builder.create<arith::MaxNumFOp>(loc, map.lookup(maxnum.getLhs()),
                                               map.lookup(maxnum.getRhs())));
      continue;
    }
    if (auto minnum = dyn_cast<arith::MinNumFOp>(op)) {
      map.map(minnum.getResult(),
              builder.create<arith::MinNumFOp>(loc, map.lookup(minnum.getLhs()),
                                               map.lookup(minnum.getRhs())));
      continue;
    }
    if (auto cmp = dyn_cast<arith::CmpFOp>(op)) {
      map.map(cmp.getResult(),
              builder.create<arith::CmpFOp>(loc, cmp.getPredicate(),
                                            map.lookup(cmp.getLhs()),
                                            map.lookup(cmp.getRhs())));
      continue;
    }
    if (auto select = dyn_cast<arith::SelectOp>(op)) {
      map.map(select.getResult(), builder.create<arith::SelectOp>(
                                      loc, map.lookup(select.getCondition()),
                                      map.lookup(select.getTrueValue()),
                                      map.lookup(select.getFalseValue())));
      continue;
    }

    op.emitWarning("unexpected op after float reduce combiner legalization "
                   "check, cloning body as-is");
    return cloneOriginalBody();
  }

  auto yield = cast<linalg::YieldOp>(body.getTerminator());
  return map.lookup(yield.getValues().front());
}

static LogicalResult lowerReduce(PatternRewriter &rewriter, Operation *op,
                                 Value input, Value outInit, Region &combiner,
                                 ArrayRef<int64_t> reduceDims) {
  auto loc = op->getLoc();
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  auto outType = dyn_cast<RankedTensorType>(outInit.getType());
  if (!inputType || !outType)
    return failure();

  auto inputRank = inputType.getRank();
  auto outRank = outType.getRank();

  auto inputElemTy = dyn_cast<FloatType>(inputType.getElementType());
  bool useF32Accumulation = inputElemTy && inputElemTy.getWidth() < 32 &&
                            canLegalizeRegionToF32(combiner);

  auto promoteToF32IfNeeded = [&](OpBuilder &builder, Value v) -> Value {
    if (!useF32Accumulation)
      return v;
    auto ty = dyn_cast<FloatType>(v.getType());
    if (!ty || ty.isF32())
      return v;
    return builder.create<arith::ExtFOp>(loc, builder.getF32Type(), v);
  };

  auto convertFromF32IfNeeded = [&](OpBuilder &builder, Value v,
                                    Type dstTy) -> Value {
    if (!useF32Accumulation || v.getType() == dstTy)
      return v;
    if (!isa<FloatType>(dstTy))
      return v;
    return builder.create<arith::TruncFOp>(loc, dstTy, v);
  };

  assert(llvm::is_sorted(reduceDims));
  [[maybe_unused]] auto isUnique = [](ArrayRef<int64_t> a) {
    SetVector<int64_t> unique;
    for (auto v : a)
      unique.insert(v);
    return unique.size() == a.size();
  };
  assert(isUnique(reduceDims));
  [[maybe_unused]] auto isValidReduceDims = [&inputRank](ArrayRef<int64_t> a) {
    return llvm::all_of(
        a, [inputRank](int64_t d) { return d >= 0 && d < inputRank; });
  };
  assert(!reduceDims.empty() && isValidReduceDims(reduceDims));

  SmallVector<Value, 4> outDims;
  outDims.reserve(outRank);
  for (int64_t i = 0; i < outRank; i++)
    outDims.push_back(rewriter.createOrFold<tensor::DimOp>(loc, outInit, i));

  SmallVector<Value, 4> reduceSizes;
  reduceSizes.reserve(reduceDims.size());
  for (auto d : reduceDims)
    reduceSizes.push_back(rewriter.createOrFold<tensor::DimOp>(loc, input, d));

  SmallVector<int64_t, 4> inDimToOutPos(inputRank, -1);
  SmallVector<int64_t, 4> inDimToReducePos(inputRank, -1);

  auto isReduceDim = [&reduceDims](int64_t d) {
    return llvm::binary_search(reduceDims, d);
  };

  int64_t outPos = 0;
  int64_t reducePos = 0;
  for (int64_t d = 0; d < inputRank; d++) {
    if (isReduceDim(d))
      inDimToReducePos[d] = reducePos++;
    else
      inDimToOutPos[d] = outPos++;
  }

  if (!reduceDims.empty()) {
    [[maybe_unused]] auto expectedOutRank =
        inputRank - static_cast<int64_t>(reduceDims.size());
    assert(outRank == expectedOutRank);
  }

  auto makeInputIdxs = [&inputRank, &isReduceDim, &inDimToReducePos,
                        &inDimToOutPos](ValueRange outIvs,
                                        ValueRange reduceIvs) {
    SmallVector<Value, 4> idxs(inputRank);
    for (int64_t d = 0; d < inputRank; d++) {
      if (isReduceDim(d))
        idxs[d] = reduceIvs[inDimToReducePos[d]];
      else
        idxs[d] = outIvs[inDimToOutPos[d]];
    }
    return idxs;
  };

  Value allReduceDimsSizeOne = rewriter.create<arith::ConstantIntOp>(loc, 1, 1);
  Value c0 = rewriter.create<arith::ConstantIndexOp>(loc, 0);
  Value c1 = rewriter.create<arith::ConstantIndexOp>(loc, 1);
  for (auto sz : reduceSizes) {
    Value is1 =
        rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, sz, c1);
    allReduceDimsSizeOne =
        rewriter.create<arith::AndIOp>(loc, allReduceDimsSizeOne, is1);
  }

  auto leafOuter = [&reduceDims, &c0, &loc, &input, &makeInputIdxs,
                    &allReduceDimsSizeOne, &combiner, &reduceSizes,
                    &promoteToF32IfNeeded, &convertFromF32IfNeeded, &outType,
                    useF32Accumulation](OpBuilder &builder, Value acc,
                                        ValueRange outIvs) -> Value {
    SmallVector<Value, 4> reduceZeros(reduceDims.size(), c0);
    Value first = builder.create<tensor::ExtractOp>(
        loc, input, makeInputIdxs(outIvs, reduceZeros));
    Value firstAcc = promoteToF32IfNeeded(builder, first);

    auto ifOp = builder.create<scf::IfOp>(
        loc, allReduceDimsSizeOne,
        [&first, &acc, &outIvs](OpBuilder &builder, Location loc) {
          Value res = builder.create<tensor::InsertOp>(loc, first, acc, outIvs);
          builder.create<scf::YieldOp>(loc, res);
        },
        [&c0, &input, &makeInputIdxs, &outIvs, &combiner, &firstAcc,
         &reduceSizes, &acc, &promoteToF32IfNeeded, &convertFromF32IfNeeded,
         &outType, useF32Accumulation](OpBuilder &builder, Location loc) {
          auto reduceLeaf = [&loc, &c0, &input, &makeInputIdxs, &outIvs,
                             &combiner, &promoteToF32IfNeeded,
                             useF32Accumulation](OpBuilder &builder, Value acc,
                                                 ValueRange reduceIvs) {
            Value isFirstElement =
                builder.create<arith::ConstantIntOp>(loc, 1, 1);
            for (auto iv : reduceIvs) {
              Value eq0 = builder.create<arith::CmpIOp>(
                  loc, arith::CmpIPredicate::eq, iv, c0);
              isFirstElement =
                  builder.create<arith::AndIOp>(loc, isFirstElement, eq0);
            }

            auto stepIf = builder.create<scf::IfOp>(
                loc, isFirstElement,
                [&acc](OpBuilder &builder, Location loc) {
                  builder.create<scf::YieldOp>(loc, acc);
                },
                [&input, &makeInputIdxs, &outIvs, &reduceIvs, &combiner, &acc,
                 &promoteToF32IfNeeded,
                 useF32Accumulation](OpBuilder &builder, Location loc) {
                  Value in = builder.create<tensor::ExtractOp>(
                      loc, input, makeInputIdxs(outIvs, reduceIvs));
                  in = promoteToF32IfNeeded(builder, in);
                  Value next =
                      evalCombiner(builder, loc, combiner, ValueRange{in, acc},
                                   useF32Accumulation);
                  builder.create<scf::YieldOp>(loc, next);
                });

            return stepIf.getResult(0);
          };

          Value accFinal =
              buildNest(builder, loc, firstAcc, reduceSizes, reduceLeaf);
          accFinal = convertFromF32IfNeeded(builder, accFinal,
                                            outType.getElementType());
          Value res =
              builder.create<tensor::InsertOp>(loc, accFinal, acc, outIvs);
          builder.create<scf::YieldOp>(loc, res);
        });

    return ifOp.getResult(0);
  };

  Value result = buildNest(rewriter, loc, outInit, outDims, leafOuter);
  rewriter.replaceOp(op, result);
  return success();
}

struct HandleReduceOpPattern final : public OpRewritePattern<linalg::ReduceOp> {
  HandleReduceOpPattern(MLIRContext *context, bool onlyScalarizeTagged)
      : OpRewritePattern<linalg::ReduceOp>(context),
        onlyScalarizeTagged(onlyScalarizeTagged) {}

  LogicalResult matchAndRewrite(linalg::ReduceOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics() || op.getRegion().getNumArguments() != 2)
      return failure();
    if (hacc::isSkippable(op))
      return failure();
    bool tagged = op->hasAttr(kForceScalarizeReduceAttr);
    if (onlyScalarizeTagged && !tagged)
      return failure();
    if (!tagged && hacc::isLegalToAutoVectorizeReduce(op))
      return failure();

    SmallVector<unsigned, 2> reduceDims;
    op.getReductionDims(reduceDims);
    if (reduceDims.empty())
      return failure();
    return lowerReduce(rewriter, op, op.getDpsInputOperand(0)->get(),
                       op.getDpsInitOperand(0)->get(), op.getRegion(),
                       llvm::to_vector_of<int64_t>(reduceDims));
  }

private:
  bool onlyScalarizeTagged;
};

} // namespace

void mlir::hivm::populateGenericUnrollerPatterns(RewritePatternSet &patterns,
                                                 bool onlyScalarizeTagged) {
  patterns.add<HandleReduceOpPattern>(patterns.getContext(),
                                      onlyScalarizeTagged);
}

LogicalResult
mlir::hivm::unrollGenericReductions(ArrayRef<func::FuncOp> functions,
                                    bool onlyScalarizeTagged,
                                    std::string &error) {
  error.clear();
  if (functions.empty())
    return success();

  MLIRContext *context = functions.front()->getContext();
  RewritePatternSet patterns(context);
  populateGenericUnrollerPatterns(patterns, onlyScalarizeTagged);
  FrozenRewritePatternSet frozen(std::move(patterns));

  for (func::FuncOp function : functions) {
    if (failed(applyPatternsGreedily(function, frozen))) {
      error = "failed to unroll generic reductions in '" +
              function.getSymName().str() + "'";
      return failure();
    }
    if (failed(verify(function))) {
      error = "verification failed after unrolling generic reductions in '" +
              function.getSymName().str() + "'";
      return failure();
    }
  }
  return success();
}

DiagnosedSilenceableFailure
HIVMUnrollGenericOp::apply(TransformRewriter &, TransformResults &results,
                           TransformState &state) {
  SmallVector<func::FuncOp> functions;
  SmallVector<Operation *> unrolled;
  for (Operation *payloadOp : state.getPayloadOps(getVfs())) {
    auto function = dyn_cast<func::FuncOp>(payloadOp);
    if (!function)
      return emitDefiniteFailure() << "expected only function operations";
    functions.push_back(function);
    unrolled.push_back(payloadOp);
  }

  std::string error;
  if (failed(
          unrollGenericReductions(functions, getOnlyScalarizeTagged(), error)))
    return emitDefiniteFailure() << error;

  results.set(cast<OpResult>(getResult()), unrolled);
  return DiagnosedSilenceableFailure::success();
}

void HIVMUnrollGenericOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  consumesHandle(getVfsMutable(), effects);
  producesHandle(getOperation()->getOpResults(), effects);
  modifiesPayload(effects);
}
