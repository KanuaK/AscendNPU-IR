//===- ScalarLoops.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Conversion/Compute/ScalarLoops.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"

using namespace mlir;
namespace {
SmallVector<Value> projectIndices(OpBuilder &b, Location loc, AffineMap map,
                                  ValueRange ivs) {
  SmallVector<Value> indices;
  for (AffineExpr expr : map.getResults()) {
    if (auto dim = dyn_cast<AffineDimExpr>(expr))
      indices.push_back(ivs[dim.getPosition()]);
    else
      indices.push_back(b.createOrFold<affine::AffineApplyOp>(
          loc, AffineMap::get(map.getNumDims(), 0, expr), ivs));
  }
  return indices;
}
} // namespace

bool bishengir::compute::hasCanonicalScalarBody(linalg::LinalgOp op) {
  auto build = op.getRegionBuilder();
  if (!build)
    return false;
  Region &actual = op->getRegion(0);
  Region expected;
  Block &body = expected.emplaceBlock();
  for (BlockArgument argument : actual.front().getArguments())
    body.addArgument(argument.getType(), op.getLoc());
  ImplicitLocOpBuilder builder(op.getLoc(), op.getContext());
  builder.setInsertionPointToEnd(&body);
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
  build(builder, body, op->getAttrs());
#else
  build(builder, body, op->getAttrs(), [&] {
    return op.emitOpError("cannot construct its canonical scalar body");
  });
#endif
  return OperationEquivalence::isRegionEquivalentTo(
      &actual, &expected, OperationEquivalence::IgnoreLocations);
}

SmallVector<Value> bishengir::compute::inlineScalarBody(OpBuilder &builder,
                                                        linalg::LinalgOp op,
                                                        ValueRange arguments,
                                                        ValueRange indices) {
  Block &body = op->getRegion(0).front();
  IRMapping mapping;
  for (auto [argument, value] : llvm::zip_equal(body.getArguments(), arguments))
    if (value)
      mapping.map(argument, value);
  for (Operation &scalar : body.without_terminator()) {
    if (auto index = dyn_cast<linalg::IndexOp>(scalar)) {
      mapping.map(index.getResult(), indices[index.getDim()]);
      continue;
    }
    builder.clone(scalar, mapping);
  }
  return llvm::map_to_vector(body.getTerminator()->getOperands(), [&](Value v) {
    return mapping.lookupOrDefault(v);
  });
}

LogicalResult
bishengir::compute::lowerToScalarLoops(linalg::LinalgOp op,
                                       PatternRewriter &rewriter) {
  bool tensors = op.hasPureTensorSemantics();
  if ((!tensors && !op.hasPureBufferSemantics()) || !op.getShapesToLoopsMap() ||
      op->getNumRegions() != 1 || !llvm::hasSingleElement(op->getRegion(0)) ||
      llvm::any_of(op.getIndexingMapsArray(),
                   [](AffineMap m) { return m.getNumSymbols() != 0; }))
    return rewriter.notifyMatchFailure(
        op,
        "expected a ranked structured operation with computable loop bounds");

  Location loc = op.getLoc();
  SmallVector<Value> lower, upper, steps;
  for (Range r : op.createLoopRanges(rewriter, loc)) {
    lower.push_back(getValueOrCreateConstantIndexOp(rewriter, loc, r.offset));
    upper.push_back(getValueOrCreateConstantIndexOp(rewriter, loc, r.size));
    steps.push_back(getValueOrCreateConstantIndexOp(rewriter, loc, r.stride));
  }
  SmallVector<Value> inits = llvm::to_vector(op.getDpsInits());
  auto nest = scf::buildLoopNest(
      rewriter, loc, lower, upper, steps,
      tensors ? ValueRange(inits) : ValueRange{},
      [&](OpBuilder &b, Location point, ValueRange ivs,
          ValueRange carried) -> scf::ValueVector {
        Block &body = op->getRegion(0).front();
        SmallVector<Value> arguments(body.getNumArguments());
        SmallVector<SmallVector<Value>> destIndices;
        for (OpOperand &operand : op->getOpOperands()) {
          unsigned pos = operand.getOperandNumber();
          auto arg = body.getArgument(pos);
          bool output = op.isDpsInit(&operand);
          Value value = operand.get();
          if (output && tensors)
            value = carried[pos - op.getNumDpsInputs()];
          if (!op.isScalar(&operand)) {
            auto indices = projectIndices(
                b, point, op.getMatchingIndexingMap(&operand), ivs);
            if (output)
              destIndices.push_back(indices);
            if (arg.use_empty())
              continue;
            if (tensors)
              value = b.create<tensor::ExtractOp>(point, value, indices);
            else
              value = b.create<memref::LoadOp>(point, value, indices);
          }
          arguments[pos] = value;
        }
        scf::ValueVector results;
        for (auto [i, next] :
             llvm::enumerate(inlineScalarBody(b, op, arguments, ivs))) {
          if (tensors)
            results.push_back(b.create<tensor::InsertOp>(
                point, next, carried[i], destIndices[i]));
          else
            b.create<memref::StoreOp>(point, next, inits[i], destIndices[i]);
        }
        return results;
      });
  rewriter.replaceOp(op, nest.results);
  return success();
}
