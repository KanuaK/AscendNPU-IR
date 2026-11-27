//===- Matmul.cpp - Compat HFusion to HIVM matmul conversion ----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Compat/HFusion/DeviceMapping.h"
#include "bishengir/Conversion/ToHIVM/Utils.h"

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/Support/ErrorHandling.h"

#include <optional>

using namespace mlir;
using namespace bishengir::to_hivm;

namespace {

constexpr llvm::StringLiteral kPostVectorFuncTagName = "post_vector_func";
constexpr llvm::StringLiteral kPostVectorFuncArgsTagName =
    "post_vector_func_args";

bool isI8LikeTensor(Value value) {
  auto tensorType = dyn_cast<RankedTensorType>(value.getType());
  if (!tensorType)
    return false;
  auto intType = dyn_cast<IntegerType>(tensorType.getElementType());
  return intType && intType.getWidth() == 8;
}

bool isFormatMatchedFp8Type(Type elementType, hfusion::Dataformat format) {
  switch (format) {
  case hfusion::Dataformat::FP8E5M2_T:
    return elementType.isFloat8E5M2();
  case hfusion::Dataformat::FP8E4M3_T:
    return elementType.isFloat8E4M3FN();
  case hfusion::Dataformat::FP4E2M1_T:
    return false;
  }
  llvm_unreachable("unsupported matmul_mx data format");
}

Value getBitcastInput(Value value) {
  Operation *defOp = value.getDefiningOp();
  if (!defOp)
    return {};
  if (auto bitcastOp = dyn_cast<arith::BitcastOp>(defOp))
    return bitcastOp->getOperand(0);
  if (auto bitcastOp = dyn_cast<hfusion::BitcastOp>(defOp))
    return bitcastOp.getInputs().front();
  return {};
}

FailureOr<Value>
getFormattedI8Source(Value input, std::optional<hfusion::Dataformat> format) {
  if (!format)
    return failure();

  Value bitcastInput = getBitcastInput(input);
  if (!bitcastInput)
    return failure();

  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  auto sourceType = dyn_cast<RankedTensorType>(bitcastInput.getType());
  if (!inputType || !sourceType)
    return failure();

  if (!isI8LikeTensor(bitcastInput))
    return failure();

  if (inputType.getShape() != sourceType.getShape())
    return failure();

  if (!isFormatMatchedFp8Type(inputType.getElementType(), *format))
    return failure();

  return bitcastInput;
}

/// Fold formatted i8 storage through an i8->fp8 bitcast before converting
/// matmul_mx on register-based targets.
struct InlineMatmulMxInputBitcastPattern
    : public OpRewritePattern<hfusion::MatMulMxOp> {
  using OpRewritePattern<hfusion::MatMulMxOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::MatMulMxOp op,
                                PatternRewriter &rewriter) const override {
    FailureOr<Value> lhsSource =
        getFormattedI8Source(op.getInputA(), op.getLhsFormat());
    if (failed(lhsSource)) {
      return rewriter.notifyMatchFailure(
          op, "lhs is not a matching i8-to-fp8 bitcast");
    }

    FailureOr<Value> rhsSource =
        getFormattedI8Source(op.getInputB(), op.getRhsFormat());
    if (failed(rhsSource)) {
      return rewriter.notifyMatchFailure(
          op, "rhs is not a matching i8-to-fp8 bitcast");
    }

    OperationState state(op.getLoc(), op->getName());
    state.addOperands(
        {*lhsSource, *rhsSource, op.getScaleA(), op.getScaleB(), op.getAcc()});
    state.addTypes(op->getResultTypes());
    state.addAttributes(op->getAttrs());

    Operation *newOp = rewriter.create(state);
    rewriter.replaceOp(op, newOp->getResults());
    return success();
  }
};

struct HFusionMatMulMxOpToHIVM : public OpRewritePattern<hfusion::MatMulMxOp> {
  using OpRewritePattern<hfusion::MatMulMxOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::MatMulMxOp op,
                                PatternRewriter &rewriter) const override {
    OpBuilder::InsertionGuard guard(rewriter);
    Value inputA = op.getDpsInputOperand(0)->get();
    Value inputB = op.getDpsInputOperand(1)->get();
    bool transposeA = false;
    bool transposeB = false;

    if (auto l1ATransposeOp = inputA.getDefiningOp<linalg::TransposeOp>()) {
      transposeA = true;
      inputA = l1ATransposeOp.getInput();
    }
    if (auto l1BTransposeOp = inputB.getDefiningOp<linalg::TransposeOp>()) {
      transposeB = true;
      inputB = l1BTransposeOp.getInput();
    }

    MmadInitConditionResult initInfo =
        extractMmadInitCondition(op, op.getDpsInitOperand(0)->get(), rewriter);

    Value zeroCst = rewriter.create<arith::ConstantOp>(
        op.getLoc(), rewriter.getIndexAttr(0));
    auto lhsFmt = op.getLhsFormat();
    auto rhsFmt = op.getRhsFormat();
    IntegerAttr lhsAttr =
        lhsFmt ? rewriter.getI32IntegerAttr(static_cast<int32_t>(*lhsFmt))
               : IntegerAttr();
    IntegerAttr rhsAttr =
        rhsFmt ? rewriter.getI32IntegerAttr(static_cast<int32_t>(*rhsFmt))
               : IntegerAttr();
    UnitAttr transposeAAttr = transposeA ? rewriter.getUnitAttr() : UnitAttr();
    UnitAttr transposeBAttr = transposeB ? rewriter.getUnitAttr() : UnitAttr();

    Operation *newResult =
        rewriter
            .create<hivm::MmadMxL1Op>(
                op.getLoc(), op->getResultTypes(), inputA, inputB,
                op.getScaleA(), op.getScaleB(), initInfo.initCondition, zeroCst,
                zeroCst, zeroCst, initInfo.updatedInit, lhsAttr, rhsAttr,
                transposeAAttr, transposeBAttr, /*per_channel_bias=*/Value{})
            .getOperation();

    rewriter.replaceOp(op, newResult->getResults());
    return success();
  }
};

struct HFusionGroupMatmulOpToHIVM
    : public OpRewritePattern<hfusion::GroupMatmulOp> {
  using OpRewritePattern<hfusion::GroupMatmulOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::GroupMatmulOp op,
                                PatternRewriter &rewriter) const override {
    OpBuilder::InsertionGuard guard(rewriter);
    auto inputs = op.getDpsInputs();
    Value operand1 = inputs[0], operand2 = inputs[1], experts = inputs[2];
    Value result = op.getDpsInitOperand(0)->get();

    if (op.hasPureBufferSemantics()) {
      rewriter.replaceOpWithNewOp<hivm::MixGroupMatmulOp>(
          op, op->getResultTypes(), operand1, operand2, experts, result,
          UnitAttr{}, UnitAttr{});
      return success();
    }
    if (!op.hasPureTensorSemantics())
      return rewriter.notifyMatchFailure(
          op, "expected tensor or buffer group matmul");

    SmallVector<std::pair<func::CallOp, func::FuncOp>> dummyOps;
    if (auto func = op->getParentOfType<func::FuncOp>()) {
      if (auto mod = func->getParentOfType<ModuleOp>()) {
        for (Operation *userOp : op->getUsers()) {
          if (auto callOp = dyn_cast<func::CallOp>(userOp)) {
            auto callee = mod.lookupSymbol<func::FuncOp>(callOp.getCallee());
            if (callee && callee->getAttr(hacc::DummyFuncAttr::name))
              dummyOps.emplace_back(callOp, callee);
          }
        }
      }
    }
    bool hasFusedInputs =
        getAnnotateOpWithAttr(op->getResult(0), kPostVectorFuncArgsTagName)
            .has_value() ||
        getAnnotateOpWithAttr(
            op->getResult(0),
            hacc::stringifyEnum(hacc::KernelArgType::kWorkspace))
            .has_value();
    if (hasFusedInputs &&
        (dummyOps.size() != 1 || dummyOps.front().first.getNumOperands() == 0))
      return rewriter.notifyMatchFailure(
          op, "fused matmul requires one direct dummy call");
    if (hasFusedInputs)
      result = dummyOps.front().first->getOperands().back();

    SmallVector<Value> postVecIns;
    SmallVector<Value> workspaceIns;
    Value tilingParams;

    if (auto tilingMark = getAnnotateOpWithAttr(
            op->getResult(0),
            hacc::stringifyEnum(hacc::KernelArgType::kTilingStruct))) {
      auto markOp = cast<annotation::MarkOp>(*tilingMark);
      tilingParams = markOp.getValues().front();
      rewriter.eraseOp(markOp);
    }

    for (Operation *annotateOp : getAllAnnotateOpsWithAttr(
             op->getResult(0),
             hacc::stringifyEnum(hacc::KernelArgType::kWorkspace))) {
      auto markOp = cast<annotation::MarkOp>(annotateOp);
      if (markOp.getSrc() != op->getResult(0))
        continue;
      for (Value value : markOp.getValues()) {
        if (Operation *defineOp = value.getDefiningOp())
          rewriter.setInsertionPointAfter(defineOp);
        auto tensorType = cast<TensorType>(value.getType());
        auto shapes = tensorType.getShape();
        if (shapes.size() > 1) {
          ReassociationIndices associationIndices;
          for (size_t i = 0; i < shapes.size(); ++i)
            associationIndices.push_back(i);
          value = rewriter.create<tensor::CollapseShapeOp>(
              value.getLoc(), value, associationIndices);
        }
        workspaceIns.push_back(value);
      }
      rewriter.eraseOp(annotateOp);
    }

    for (Operation *annotateOp : getAllAnnotateOpsWithAttr(
             op->getResult(0), kPostVectorFuncArgsTagName)) {
      auto markOp = cast<annotation::MarkOp>(annotateOp);
      if (markOp.getSrc() != op->getResult(0))
        continue;
      for (Value value : markOp.getValues())
        postVecIns.push_back(value);
      rewriter.eraseOp(annotateOp);
    }

    Attribute postVAttr = op->getAttr(kPostVectorFuncTagName);

    Operation *newOp = nullptr;
    if (workspaceIns.empty() && postVecIns.empty()) {
      rewriter.setInsertionPoint(op);
      newOp = rewriter.replaceOpWithNewOp<hivm::MixGroupMatmulOp>(
          op, TypeRange{result.getType()}, operand1, operand2, experts, result,
          ValueRange{}, ValueRange{}, ValueRange{}, tilingParams, Value{},
          Value{}, Value{}, UnitAttr{}, UnitAttr{}, hivm::DescaleModeAttr{});
    } else {
      rewriter.setInsertionPointAfter(dummyOps.back().first);
      newOp = rewriter.replaceOpWithNewOp<hivm::MixGroupMatmulOp>(
          dummyOps.back().first, /*result=*/TypeRange{result.getType()},
          /*a=*/operand1, /*b=*/operand2, /*tokens_per_expert=*/experts,
          /*c=*/op.getDpsInitOperand(0)->get(),
          /*postVecFuncIns=*/postVecIns,
          /*postVecFuncOuts=*/SmallVector<Value>{}, workspaceIns, tilingParams,
          /*commParams=*/Value{}, /*bias=*/Value{}, /*descale=*/Value{},
          /*aTranspose=*/UnitAttr{}, /*bTranspose=*/UnitAttr{},
          /*descaleMode=*/hivm::DescaleModeAttr{});
      rewriter.eraseOp(op);
    }

    if (postVAttr)
      newOp->setAttr(kPostVectorFuncTagName, postVAttr);
    return success();
  }
};

} // namespace

void bishengir::compat::populateHFusionMatmulPatternsAndLegality(
    RewritePatternSet &patterns, ConversionTarget &target,
    DeviceMappingOptions options) {
  MLIRContext *context = patterns.getContext();
  const bool registerBased = options.registerBased;

  target.addIllegalOp<hfusion::GroupMatmulOp>();
  // hfusion::MatMulMxOp is only convertible on register-based targets (where
  // it lowers to hivm::MmadMxL1Op). Capture `registerBased` by value so
  // concurrent or interleaved targets never contaminate each other.
  target.addDynamicallyLegalOp<hfusion::MatMulMxOp>(
      [registerBased](Operation *) { return !registerBased; });

  if (options.matmul == MatmulMapping::CoreOp)
    patterns.add<HFusionGroupMatmulOpToHIVM>(context);

  if (registerBased) {
    patterns.add<InlineMatmulMxInputBitcastPattern>(context, PatternBenefit(2));
    patterns.add<HFusionMatMulMxOpToHIVM>(context);
  }
}
