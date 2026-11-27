//===- ComputeHints.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Conversion/Compute/TensorCompute.h"
#include "bishengir/Dialect/HIVM/Utils/NumericCastUtils.h"
#include "bishengir/Frontend/TritonKernel.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"

using namespace mlir;

// Existing Triton wheels attach this legacy hint to a narrowing dot result.
// For IEEE f16/bf16/f32/f64, widening is exact and RTNE narrowing is standard
// Arith.
bool bishengir::frontend::canImportTritonComputeAttribute(
    Operation *op, NamedAttribute entry) {
  if (entry.getName() != "round_mode" ||
      entry.getValue().getDialect().getNamespace() != "hfusion" ||
      !isa<arith::ExtFOp, arith::TruncFOp>(op) ||
      hivm::decodeNumericRoundModeAttr(entry.getValue()) !=
          hivm::RoundMode::RINT)
    return false;
  auto ordinaryFloat = [](Type type) {
    auto t = getElementTypeOrSelf(type);
    return t.isF16() || t.isBF16() || t.isF32() || t.isF64();
  };
  if (!ordinaryFloat(op->getOperand(0).getType()) ||
      !ordinaryFloat(op->getResult(0).getType()))
    return false;
  if (auto trunc = dyn_cast<arith::TruncFOp>(op))
    if (auto mode = trunc.getRoundingmode();
        mode && *mode != arith::RoundingMode::to_nearest_even)
      return false;
  auto saturate = op->getAttr(hivm::kCastEnableSaturateAttrName);
  return (!saturate ||
          (isa<BoolAttr>(saturate) && !cast<BoolAttr>(saturate).getValue())) &&
         !op->hasAttr(hivm::kCastEnableOverflowAttrName);
}

static void importRoundHints(ModuleOp module) {
  module.walk([](Operation *op) {
    Attribute attr = op->getAttr("round_mode");
    if (!attr ||
        !bishengir::frontend::canImportTritonComputeAttribute(
            op, NamedAttribute(StringAttr::get(op->getContext(), "round_mode"),
                               attr)))
      return;
    if (auto trunc = dyn_cast<arith::TruncFOp>(op))
      trunc.setRoundingmodeAttr(arith::RoundingModeAttr::get(
          op->getContext(), arith::RoundingMode::to_nearest_even));
    op->removeAttr("round_mode");
  });
}

// Triton reduces input pairs; it has no initial (value, index) pair. Some
// adapters use two fills to satisfy the Linalg outs contract. In an all-NaN
// row, an ordered comparison can leave that synthetic index in the output.
static void importIndexedReduction(linalg::ReduceOp op) {
  auto mode = op->getAttrOfType<StringAttr>("reduce_mode");
  if (!mode || (mode != "max_with_index" && mode != "min_with_index") ||
      op.getInputs().size() != 2 || op.getInits().size() != 2 ||
      op.getDimensions().size() != 1)
    return;
  auto kernel = op->getParentOfType<func::FuncOp>();
  auto source = dyn_cast<RankedTensorType>(op.getInputs().front().getType());
  auto left = op->getAttrOfType<StringAttr>("tie_break_left");
  auto unsignedSrc = op->getAttrOfType<StringAttr>("unsigned_src");
  if (!kernel || !kernel->hasAttr("global_kernel") || !source || !left ||
      !unsignedSrc || !isa<FloatType>(source.getElementType()) ||
      (left != "true" && left != "false") || unsignedSrc != "false")
    return;
  auto valueFill = op.getInits()[0].getDefiningOp<linalg::FillOp>();
  auto indexFill = op.getInits()[1].getDefiningOp<linalg::FillOp>();
  if (!valueFill || !indexFill)
    return;
  Value values = valueFill.getDpsInitOperand(0)->get();
  Value indices = indexFill.getDpsInitOperand(0)->get();
  if (!values.getDefiningOp<tensor::EmptyOp>() ||
      !indices.getDefiningOp<tensor::EmptyOp>())
    return;
  llvm::APFloat extremum(0.0f);
  llvm::APInt sentinel;
  if (!matchPattern(valueFill.getDpsInputOperand(0)->get(),
                    m_ConstantFloat(&extremum)) ||
      !extremum.isInfinity() ||
      extremum.isNegative() != (mode == "max_with_index") ||
      !matchPattern(indexFill.getDpsInputOperand(0)->get(),
                    m_ConstantInt(&sentinel)) ||
      (left == "true" ? !sentinel.isMaxSignedValue() : !sentinel.isAllOnes()))
    return;
  op->setAttr(bishengir::compute::kSeedFromFirstInput,
              UnitAttr::get(op.getContext()));
}

void bishengir::frontend::importTritonComputeHints(ModuleOp module) {
  importRoundHints(module);
  module.walk(importIndexedReduction);
}
