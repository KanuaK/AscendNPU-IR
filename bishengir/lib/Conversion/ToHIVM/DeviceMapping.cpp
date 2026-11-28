//===- DeviceMapping.cpp - Standard Linalg to HIVM Conversion ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Conversion/ToHIVM/DeviceMapping.h"
#include "bishengir/Conversion/Compute/ScalarLoops.h"
#include "bishengir/Conversion/ToHIVM/Utils.h"

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Interfaces/ExtraBufferOpInterface.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Transforms/DialectConversion.h"

#include <type_traits>

using namespace mlir;
using namespace bishengir::to_hivm;

namespace {

bool isUnsignedLinalgMinMaxFn(linalg::BinaryFn kind) {
  return kind == linalg::BinaryFn::max_unsigned ||
         kind == linalg::BinaryFn::min_unsigned;
}

bool hasMatchingElementTypes(DestinationStyleOpInterface dpsOp) {
  if (dpsOp.getNumDpsInits() != 1)
    return false;
  Type outElemTy = getElementTypeOrSelf(dpsOp.getDpsInits()[0].getType());
  for (Value input : dpsOp.getDpsInputs()) {
    if (getElementTypeOrSelf(input.getType()) != outElemTy)
      return false;
  }
  return true;
}

template <typename HIVMOpTy>
Operation *createLinalgElemwiseHIVMOp(PatternRewriter &rewriter, Operation *op,
                                      bool registerBased) {
  auto dpsOp = cast<DestinationStyleOpInterface>(op);
  Location loc = dpsOp->getLoc();
  auto resultTypes = dpsOp->getResultTypes();
  auto inputs = dpsOp.getDpsInputs();
  auto inits = dpsOp.getDpsInits();

  if (registerBased) {
    bool isSigned = true;
    if (auto binOp = dyn_cast<linalg::ElemwiseBinaryOp>(op)) {
      linalg::BinaryFn kind = binOp.getFun();
      if (kind == linalg::BinaryFn::div_unsigned ||
          isUnsignedLinalgMinMaxFn(kind)) {
        isSigned = false;
      }
    }

    if constexpr (std::is_base_of_v<
                      hivm::detail::ExtraBufferOpInterfaceTrait<HIVMOpTy>,
                      HIVMOpTy>) {
      if constexpr (std::is_same_v<HIVMOpTy, hivm::VDivOp>) {
        return rewriter.create<HIVMOpTy>(loc, resultTypes, inputs, inits,
                                         /*temp_buffer=*/Value(), isSigned);
      } else if constexpr (std::is_same_v<HIVMOpTy, hivm::VMaxOp> ||
                           std::is_same_v<HIVMOpTy, hivm::VMinOp>) {
        return rewriter.create<HIVMOpTy>(loc, resultTypes, inputs, inits,
                                         isSigned);
      } else {
        return rewriter.create<HIVMOpTy>(loc, resultTypes, inputs, inits,
                                         /*temp_buffer=*/Value());
      }
    } else {
      if constexpr (std::is_same_v<HIVMOpTy, hivm::VDivOp> ||
                    std::is_same_v<HIVMOpTy, hivm::VMaxOp> ||
                    std::is_same_v<HIVMOpTy, hivm::VMinOp>) {
        return rewriter.create<HIVMOpTy>(loc, resultTypes, inputs, inits,
                                         isSigned);
      } else {
        return rewriter.create<HIVMOpTy>(loc, resultTypes, inputs, inits);
      }
    }
  }

  if constexpr (std::is_base_of_v<
                    hivm::detail::ExtraBufferOpInterfaceTrait<HIVMOpTy>,
                    HIVMOpTy>) {
    return rewriter.create<HIVMOpTy>(loc, resultTypes, inputs, inits,
                                     /*temp_buffer=*/Value());
  } else {
    return rewriter.create<HIVMOpTy>(loc, resultTypes, inputs, inits);
  }
}

struct LinalgElemwiseUnaryOpToHIVM
    : public OpRewritePattern<linalg::ElemwiseUnaryOp> {
  LinalgElemwiseUnaryOpToHIVM(MLIRContext *ctx, bool registerBased)
      : OpRewritePattern<linalg::ElemwiseUnaryOp>(ctx),
        registerBased(registerBased) {}

  LogicalResult matchAndRewrite(linalg::ElemwiseUnaryOp op,
                                PatternRewriter &rewriter) const override {
    if (failed(rejectForeignNumericAttrs(op, rewriter)))
      return failure();
    if (!op.hasPureBufferSemantics() && !op.hasPureTensorSemantics()) {
      return rewriter.notifyMatchFailure(
          op, "linalg.elemwise_unary requires pure buffer or tensor semantics");
    }
    if (!hasMatchingElementTypes(op) ||
        !isa<FloatType>(
            getElementTypeOrSelf(op.getDpsInputOperand(0)->get())) ||
        !bishengir::compute::hasCanonicalScalarBody(op)) {
      return bishengir::compute::lowerToScalarLoops(op, rewriter);
    }

    Operation *hivmOp = nullptr;
    switch (op.getFun()) {
    case linalg::UnaryFn::exp:
      hivmOp =
          createLinalgElemwiseHIVMOp<hivm::VExpOp>(rewriter, op, registerBased);
      break;
    case linalg::UnaryFn::log:
      hivmOp =
          createLinalgElemwiseHIVMOp<hivm::VLnOp>(rewriter, op, registerBased);
      break;
    case linalg::UnaryFn::abs:
      hivmOp =
          createLinalgElemwiseHIVMOp<hivm::VAbsOp>(rewriter, op, registerBased);
      break;
    case linalg::UnaryFn::negf: {
      Value input = op.getDpsInputs()[0];
      Type elementType = getElementTypeOrSelf(input);
      if (!isa<FloatType>(elementType)) {
        return rewriter.notifyMatchFailure(
            op, "linalg.elemwise_unary<negf> requires floating-point element "
                "type");
      }
      Value negOne = rewriter.create<arith::ConstantOp>(
          op.getLoc(), elementType, rewriter.getFloatAttr(elementType, -1.0));
      hivmOp = rewriter.create<hivm::VMulOp>(op.getLoc(), op->getResultTypes(),
                                             ValueRange{input, negOne},
                                             op.getDpsInits());
      break;
    }
    default:
      return bishengir::compute::lowerToScalarLoops(op, rewriter);
    }

    convertInvalidScalarOperands(hivmOp, rewriter, registerBased);
    rewriter.replaceOp(op, hivmOp->getResults());
    return success();
  }

private:
  const bool registerBased;
};

struct LinalgElemwiseBinaryOpToHIVM
    : public OpRewritePattern<linalg::ElemwiseBinaryOp> {
  LinalgElemwiseBinaryOpToHIVM(MLIRContext *ctx, bool registerBased)
      : OpRewritePattern<linalg::ElemwiseBinaryOp>(ctx),
        registerBased(registerBased) {}

  LogicalResult matchAndRewrite(linalg::ElemwiseBinaryOp op,
                                PatternRewriter &rewriter) const override {
    if (failed(rejectForeignNumericAttrs(op, rewriter)))
      return failure();
    if (!op.hasPureBufferSemantics() && !op.hasPureTensorSemantics()) {
      return rewriter.notifyMatchFailure(
          op, "linalg.elemwise_binary requires pure buffer or tensor "
              "semantics");
    }
    if (!hasMatchingElementTypes(op) ||
        !getElementTypeOrSelf(op.getDpsInputOperand(0)->get())
             .isIntOrIndexOrFloat() ||
        !bishengir::compute::hasCanonicalScalarBody(op)) {
      return bishengir::compute::lowerToScalarLoops(op, rewriter);
    }

    // The MemBase library uses the signed template for signless integer
    // operands. Preserve the original unsigned scalar region on this target.
    if (!registerBased &&
        getElementTypeOrSelf(op.getDpsInputs()[0]).isSignlessInteger() &&
        (op.getFun() == linalg::BinaryFn::div_unsigned ||
         isUnsignedLinalgMinMaxFn(op.getFun())))
      return bishengir::compute::lowerToScalarLoops(op, rewriter);

    Operation *hivmOp = nullptr;
    switch (op.getFun()) {
    case linalg::BinaryFn::add:
      hivmOp =
          createLinalgElemwiseHIVMOp<hivm::VAddOp>(rewriter, op, registerBased);
      break;
    case linalg::BinaryFn::mul:
      hivmOp =
          createLinalgElemwiseHIVMOp<hivm::VMulOp>(rewriter, op, registerBased);
      break;
    case linalg::BinaryFn::sub:
      hivmOp =
          createLinalgElemwiseHIVMOp<hivm::VSubOp>(rewriter, op, registerBased);
      break;
    case linalg::BinaryFn::div:
    case linalg::BinaryFn::div_unsigned:
      hivmOp =
          createLinalgElemwiseHIVMOp<hivm::VDivOp>(rewriter, op, registerBased);
      break;
    case linalg::BinaryFn::max_signed:
    case linalg::BinaryFn::max_unsigned:
      hivmOp =
          createLinalgElemwiseHIVMOp<hivm::VMaxOp>(rewriter, op, registerBased);
      break;
    case linalg::BinaryFn::min_signed:
    case linalg::BinaryFn::min_unsigned:
      hivmOp =
          createLinalgElemwiseHIVMOp<hivm::VMinOp>(rewriter, op, registerBased);
      break;
    default:
      return bishengir::compute::lowerToScalarLoops(op, rewriter);
    }

    convertInvalidScalarOperands(hivmOp, rewriter, registerBased);
    rewriter.replaceOp(op, hivmOp->getResults());
    return success();
  }

private:
  const bool registerBased;
};

struct LowerLinalgGeneric : OpRewritePattern<linalg::GenericOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(linalg::GenericOp op,
                                PatternRewriter &rewriter) const override {
    if (failed(rejectForeignNumericAttrs(op, rewriter)))
      return failure();
    if (op->hasAttr("GenericAtomicRMW"))
      return rewriter.notifyMatchFailure(
          op, "adapter atomic RMW requires the atomic input mapping");
    return bishengir::compute::lowerToScalarLoops(op, rewriter);
  }
};

struct LinalgFillOpToHIVMBrcOp : public OpRewritePattern<linalg::FillOp> {
  using OpRewritePattern<linalg::FillOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::FillOp op,
                                PatternRewriter &rewriter) const override {
    if (failed(rejectForeignNumericAttrs(op, rewriter)))
      return failure();
    if (!op.hasPureBufferSemantics() && !op.hasPureTensorSemantics()) {
      return op.emitOpError(
          "linalg::FillOp should have pure buffer or tensor Semantics!");
    }
    auto inputs = op.getInputs();
    auto inits = op.getDpsInits();
    if (inputs.size() != 1 || inits.size() != 1)
      return rewriter.notifyMatchFailure(op, "expected single input and init");

    auto resultTypeRange =
        op.hasPureBufferSemantics() ? TypeRange() : TypeRange(op->getResults());
    auto hivmVBrcOp = rewriter.create<hivm::VBrcOp>(
        op.getLoc(), resultTypeRange, inputs[0], inits[0],
        rewriter.getDenseI64ArrayAttr(ArrayRef<int64_t>{}));
    rewriter.replaceOp(op, hivmVBrcOp);
    return success();
  }
};

struct LinalgBrcOpToHIVMBrcOp : public OpRewritePattern<linalg::BroadcastOp> {
  using OpRewritePattern<linalg::BroadcastOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::BroadcastOp op,
                                PatternRewriter &rewriter) const override {
    if (failed(rejectForeignNumericAttrs(op, rewriter)))
      return failure();
    if (!op.hasPureBufferSemantics() && !op.hasPureTensorSemantics()) {
      return op.emitOpError(
          "linalg::BroadcastOp should have pure buffer or tensor Semantics!");
    }

    Value expandShapeOp = createExpandShapeOp(
        rewriter, op.getLoc(), op.getInput(), op.getDimensions(),
        cast<ShapedType>(op.getInit().getType()), op.hasPureBufferSemantics());
    auto resultTypeRange =
        op.hasPureBufferSemantics() ? TypeRange() : TypeRange(op.getResult());
    auto hivmVBrcOp = rewriter.create<hivm::VBrcOp>(
        op.getLoc(), resultTypeRange, expandShapeOp, op.getInit(),
        op.getDimensionsAttr());
    rewriter.replaceOp(op, hivmVBrcOp);
    return success();
  }
};

struct LinalgToHIVMCopyOp : public OpRewritePattern<linalg::CopyOp> {
  using OpRewritePattern<linalg::CopyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::CopyOp op,
                                PatternRewriter &rewriter) const override {
    if (failed(rejectForeignNumericAttrs(op, rewriter)))
      return failure();
    Value src = *op.getInputs().begin();
    Value dst = *op.getOutputs().begin();
    auto res = op.getResultTensors();
    rewriter.replaceOpWithNewOp<hivm::CopyOp>(op, TypeRange(res), src, dst);
    return success();
  }
};

struct LinalgToHIVMTransposeOp : public OpRewritePattern<linalg::TransposeOp> {
  using OpRewritePattern<linalg::TransposeOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::TransposeOp op,
                                PatternRewriter &rewriter) const override {
    if (failed(rejectForeignNumericAttrs(op, rewriter)))
      return failure();
    if (!op.hasPureBufferSemantics() && !op.hasPureTensorSemantics()) {
      return op.emitOpError(
          "linalg::TransposeOp should have pure buffer or tensor Semantics!");
    }
    Value outputValue =
        op.hasPureBufferSemantics() ? op.getInit() : op.getResult().getBase();

    Operation *withoutAlignMarkOp = nullptr;
    for (Operation *user : outputValue.getUsers()) {
      if (auto markOp = dyn_cast<annotation::MarkOp>(user)) {
        if (markOp->getAttrDictionary().contains("transpose_without_align")) {
          withoutAlignMarkOp = user;
          break;
        }
      }
    }

    bool disableAlign = false;
    if (withoutAlignMarkOp) {
      rewriter.eraseOp(withoutAlignMarkOp);
      disableAlign = true;
    }

    auto resultTypeRange =
        op.hasPureBufferSemantics() ? TypeRange() : TypeRange(op.getResult());
    rewriter.replaceOpWithNewOp<hivm::VTransposeOp>(
        op, resultTypeRange, op.getInput(), op.getInit(),
        op.getPermutationAttr(), disableAlign);
    return success();
  }
};

} // namespace

void bishengir::populateLinalgToHIVM(RewritePatternSet &patterns,
                                     ConversionTarget &target,
                                     DeviceMappingOptions options) {
  MLIRContext *context = patterns.getContext();

  target.addLegalDialect<hivm::HIVMDialect, memref::MemRefDialect,
                         bufferization::BufferizationDialect,
                         tensor::TensorDialect, arith::ArithDialect,
                         affine::AffineDialect, scf::SCFDialect,
                         func::FuncDialect>();
  target.addIllegalDialect<linalg::LinalgDialect>();

  patterns.add<LinalgElemwiseUnaryOpToHIVM, LinalgElemwiseBinaryOpToHIVM>(
      context, options.registerBased);
  patterns
      .add<LowerLinalgGeneric, LinalgFillOpToHIVMBrcOp, LinalgBrcOpToHIVMBrcOp,
           LinalgToHIVMCopyOp, LinalgToHIVMTransposeOp>(context);

  if (options.registerBased)
    to_hivm::populateFP8CastPatterns(patterns, target);
  to_hivm::populateLinalgReductionPatterns(patterns, options);
  to_hivm::populateLinalgMatmulPatterns(patterns, options);
}
