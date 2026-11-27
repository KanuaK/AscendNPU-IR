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
        IRMapping mapping;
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
          mapping.map(arg, value);
        }
        for (Operation &scalar : body.without_terminator()) {
          if (auto index = dyn_cast<linalg::IndexOp>(scalar)) {
            mapping.map(index.getResult(), ivs[index.getDim()]);
            continue;
          }
          // Nested Linalg regions own their own index operations.
          b.clone(scalar, mapping);
        }
        scf::ValueVector results;
        for (auto [i, value] :
             llvm::enumerate(body.getTerminator()->getOperands())) {
          auto next = mapping.lookupOrDefault(value);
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
