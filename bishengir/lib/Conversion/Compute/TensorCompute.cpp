//===- TensorCompute.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Conversion/Compute/TensorCompute.h"
#include "bishengir/Dialect/Tensor/IR/TensorImpl.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
using namespace mlir;
namespace {
static bool operateOnTensors(Operation *op) {
  return llvm::all_of(op->getOperandTypes(),
                      [](Type type) { return isa<RankedTensorType>(type); });
}
template <typename UnaryOp, linalg::UnaryFn linalgFn>
struct ElementwiseOpToLinalgUnary : public OpRewritePattern<UnaryOp> {
  explicit ElementwiseOpToLinalgUnary(MLIRContext *ctx)
      : OpRewritePattern<UnaryOp>(ctx, 2) {}

  LogicalResult matchAndRewrite(UnaryOp op,
                                PatternRewriter &rewriter) const final {
    if (!operateOnTensors(op))
      return failure();
    Value inner = op.getOperand();
    SmallVector<Value> dsts;
    if (failed(
            tensor::getOrCreateDestinations(rewriter, op.getLoc(), op, dsts)))
      return failure();
    auto unaryAttr = rewriter.getAttr<linalg::UnaryFnAttr>(linalgFn);
    auto fnAttr = rewriter.getNamedAttr("fun", unaryAttr);
    rewriter.replaceOpWithNewOp<linalg::ElemwiseUnaryOp>(
        op, ValueRange{inner}, ValueRange{dsts}, ArrayRef{fnAttr});
    return success();
  }
};

template <typename BinaryOp, linalg::BinaryFn linalgFn>
struct ElementwiseOpToLinalgBinary : public OpRewritePattern<BinaryOp> {
  explicit ElementwiseOpToLinalgBinary(MLIRContext *ctx)
      : OpRewritePattern<BinaryOp>(ctx, 2) {}

  LogicalResult matchAndRewrite(BinaryOp op,
                                PatternRewriter &rewriter) const final {
    if (!operateOnTensors(op))
      return failure();
    Value lhs = op.getLhs();
    Value rhs = op.getRhs();
    SmallVector<Value> dsts;
    if (failed(
            tensor::getOrCreateDestinations(rewriter, op.getLoc(), op, dsts)))
      return failure();
    auto binaryAttr = rewriter.getAttr<linalg::BinaryFnAttr>(linalgFn);
    auto fnAttr = rewriter.getNamedAttr("fun", binaryAttr);
    rewriter.replaceOpWithNewOp<linalg::ElemwiseBinaryOp>(
        op, ValueRange{lhs, rhs}, ValueRange{dsts}, ArrayRef{fnAttr});
    return success();
  }
};

struct ConstantSplatOpToLinalgFillPattern
    : public OpRewritePattern<arith::ConstantOp> {
  using OpRewritePattern<arith::ConstantOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::ConstantOp op,
                                PatternRewriter &rewriter) const final {
    if (!isa<RankedTensorType>(op.getType()))
      return failure();

    auto shapedType = dyn_cast<ShapedType>(op.getType());
    if (!shapedType)
      return failure();

    auto denseAttr = dyn_cast<DenseIntOrFPElementsAttr>(op.getValue());
    if (!denseAttr || !denseAttr.isSplat())
      return failure();

    auto elemType = denseAttr.getElementType();
    if (!elemType.isIntOrIndexOrFloat()) {
      return failure();
    }

    auto emptyOp = mlir::tensor::createTensorEmptyOp(rewriter, op->getLoc(),
                                                     op.getResult());

    TypedAttr typedAttr =
        elemType.isIntOrIndex()
            ? (TypedAttr)*denseAttr.getValues<IntegerAttr>().begin()
            : (TypedAttr)*denseAttr.getValues<FloatAttr>().begin();
    auto inputConstantOp =
        rewriter.create<arith::ConstantOp>(op->getLoc(), elemType, typedAttr);

    auto fillOp = rewriter.create<linalg::FillOp>(
        op->getLoc(), ValueRange(inputConstantOp), ValueRange(emptyOp));
    rewriter.replaceOp(op, fillOp);
    return success();
  }
};

} // namespace

void bishengir::compute::populateArithmetic(RewritePatternSet &patterns) {
  patterns.add<
      ElementwiseOpToLinalgBinary<arith::AddFOp, linalg::BinaryFn::add>,
      ElementwiseOpToLinalgBinary<arith::AddIOp, linalg::BinaryFn::add>,
      ElementwiseOpToLinalgBinary<arith::SubFOp, linalg::BinaryFn::sub>,
      ElementwiseOpToLinalgBinary<arith::SubIOp, linalg::BinaryFn::sub>,
      ElementwiseOpToLinalgBinary<arith::MulFOp, linalg::BinaryFn::mul>,
      ElementwiseOpToLinalgBinary<arith::MulIOp, linalg::BinaryFn::mul>,
      ElementwiseOpToLinalgBinary<arith::DivFOp, linalg::BinaryFn::div>,
      ElementwiseOpToLinalgBinary<arith::DivSIOp, linalg::BinaryFn::div>,
      ElementwiseOpToLinalgBinary<arith::DivUIOp,
                                  linalg::BinaryFn::div_unsigned>,
      ElementwiseOpToLinalgBinary<arith::MaxSIOp, linalg::BinaryFn::max_signed>,
      ElementwiseOpToLinalgBinary<arith::MaxUIOp,
                                  linalg::BinaryFn::max_unsigned>,
      ElementwiseOpToLinalgBinary<arith::MinSIOp, linalg::BinaryFn::min_signed>,
      ElementwiseOpToLinalgBinary<arith::MinUIOp,
                                  linalg::BinaryFn::min_unsigned>,
      ElementwiseOpToLinalgUnary<arith::NegFOp, linalg::UnaryFn::negf>,
      ConstantSplatOpToLinalgFillPattern>(patterns.getContext());
}

void bishengir::compute::populateMath(RewritePatternSet &patterns) {
  patterns
      .add<ElementwiseOpToLinalgUnary<math::ExpOp, linalg::UnaryFn::exp>,
           ElementwiseOpToLinalgUnary<math::LogOp, linalg::UnaryFn::log>,
           ElementwiseOpToLinalgUnary<math::AbsFOp, linalg::UnaryFn::abs>,
           ElementwiseOpToLinalgUnary<math::CeilOp, linalg::UnaryFn::ceil>,
           ElementwiseOpToLinalgUnary<math::FloorOp, linalg::UnaryFn::floor>>(
          patterns.getContext());
}

bool bishengir::compute::canScalarizeTensorElementwise(Operation *op) {
  StringRef dialect = op->getName().getDialectNamespace();
  if ((dialect != "arith" && dialect != "math") || op->getNumResults() != 1 ||
      op->getNumRegions() || !op->hasTrait<OpTrait::Scalarizable>() ||
      !op->hasTrait<OpTrait::Elementwise>())
    return false;
  auto result = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!result)
    return false;
  bool hasShape = false;
  for (Type operand : op->getOperandTypes()) {
    if (auto input = dyn_cast<RankedTensorType>(operand)) {
      if (input.getRank() != result.getRank())
        return false;
      hasShape = true;
    } else if (!operand.isIntOrIndexOrFloat()) {
      return false;
    }
  }
  return hasShape;
}

namespace {
struct TensorElementwiseToGeneric : RewritePattern {
  explicit TensorElementwiseToGeneric(MLIRContext *ctx)
      : RewritePattern(MatchAnyOpTypeTag(), /*benefit=*/1, ctx) {}
  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    if (!bishengir::compute::canScalarizeTensorElementwise(op))
      return failure();
    auto type = cast<RankedTensorType>(op->getResult(0).getType());
    auto ctx = rewriter.getContext();
    AffineMap identity = rewriter.getMultiDimIdentityMap(type.getRank());
    AffineMap scalar = AffineMap::get(type.getRank(), 0, ctx);
    SmallVector<AffineMap> maps;
    Value shaped;
    for (Value operand : op->getOperands()) {
      bool tensor = isa<RankedTensorType>(operand.getType());
      maps.push_back(tensor ? identity : scalar);
      if (tensor && !shaped)
        shaped = operand;
    }
    maps.push_back(identity);
    SmallVector<Value> dynamicSizes;
    for (int64_t axis = 0; axis < type.getRank(); ++axis)
      if (type.isDynamicDim(axis))
        dynamicSizes.push_back(
            rewriter.create<tensor::DimOp>(op->getLoc(), shaped, axis));
    auto init =
        rewriter.create<tensor::EmptyOp>(op->getLoc(), type, dynamicSizes);
    SmallVector<utils::IteratorType> iterators(type.getRank(),
                                               utils::IteratorType::parallel);
    rewriter.replaceOpWithNewOp<linalg::GenericOp>(
        op, TypeRange{type}, op->getOperands(), ValueRange{init}, maps,
        iterators, [&](OpBuilder &b, Location loc, ValueRange args) {
          IRMapping map;
          for (auto [input, arg] : llvm::zip(op->getOperands(), args))
            map.map(input, arg);
          Operation *element = b.clone(*op, map);
          element->getResult(0).setType(type.getElementType());
          b.create<linalg::YieldOp>(loc, element->getResult(0));
        });
    return success();
  }
};
} // namespace

void bishengir::compute::populateTensorElementwiseFallback(
    RewritePatternSet &patterns) {
  patterns.add<TensorElementwiseToGeneric>(patterns.getContext());
}
