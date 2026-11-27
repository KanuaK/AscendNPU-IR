//===- Utils.cpp - Standard Linalg to HIVM Conversion Utilities -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Conversion/ToHIVM/Utils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMTraits.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/ErrorHandling.h"

#include <set>

using namespace mlir;

namespace bishengir::to_hivm {

SmallVector<SmallVector<int64_t, 2>>
getReAssociation(ArrayRef<int64_t> expandDims, int64_t outRank) {
  std::set<int64_t> expandDimsSet(expandDims.begin(), expandDims.end());

  SmallVector<SmallVector<int64_t, 2>> retVecVec;
  SmallVector<int64_t, 2> vec;

  int64_t i = 0;
  for (; i < outRank; ++i) {
    if (expandDimsSet.count(i)) {
      vec.push_back(i);
    } else {
      break;
    }
  }

  for (; i < outRank; ++i) {
    vec.push_back(i);
    if (!expandDimsSet.count(i + 1)) {
      retVecVec.push_back(vec);
      vec.clear();
    }
  }

  if (!vec.empty())
    retVecVec.push_back(vec);

  return retVecVec;
}

Type getExpandShapeOpResType(ShapedType shapedType, ArrayRef<int64_t> dimsArr) {
  SmallVector<int64_t> shape(shapedType.getShape());
  for (int64_t dim : dimsArr)
    shape.insert(shape.begin() + dim, 1);

  if (isa<TensorType>(shapedType))
    return shapedType.clone(shape);

  auto mem = cast<MemRefType>(shapedType);
  auto stridedLayout = dyn_cast<StridedLayoutAttr>(mem.getLayout());
  if (!stridedLayout) {
    StridedLayoutAttr layout = {};
    return MemRefType::get(shape, mem.getElementType(), layout,
                           mem.getMemorySpace());
  }

  SmallVector<int64_t> strides(stridedLayout.getStrides());
  const int64_t offset = stridedLayout.getOffset();

  for (int64_t dim : dimsArr) {
    int64_t strideVal = 1;
    if (dim == 0) {
      if (!mem.getShape().empty() && !strides.empty()) {
        if (mem.getShape()[0] != ShapedType::kDynamic &&
            strides[0] != ShapedType::kDynamic) {
          strideVal = mem.getShape()[0] * strides[0];
        } else {
          strideVal = ShapedType::kDynamic;
        }
      }
    } else {
      if (static_cast<size_t>(dim) >= strides.size() + 1)
        llvm::report_fatal_error("strides accessed index out-of-bounds");
      strideVal = strides[dim - 1];
    }
    strides.insert(strides.begin() + dim, strideVal);
  }

  auto newLayout = StridedLayoutAttr::get(mem.getContext(), offset, strides);
  return MemRefType::get(shape, mem.getElementType(), newLayout,
                         mem.getMemorySpace());
}

Value createExpandShapeOp(PatternRewriter &rewriter, Location loc,
                          Value expandSrc, ArrayRef<int64_t> dims,
                          ShapedType targetType, bool hasPureBuffer) {
  assert(expandSrc && "expandSrc shouldn't be null.");
  auto shapedType = cast<ShapedType>(expandSrc.getType());
  Type expandShapeOpResTy = getExpandShapeOpResType(shapedType, dims);
  int64_t outRank = shapedType.getRank();
  if (outRank != 0)
    outRank = targetType.getRank();
  auto reassociation = getReAssociation(dims, outRank);

  if (hasPureBuffer) {
    return rewriter.create<memref::ExpandShapeOp>(loc, expandShapeOpResTy,
                                                  expandSrc, reassociation);
  }
  return rewriter.create<tensor::ExpandShapeOp>(loc, expandShapeOpResTy,
                                                expandSrc, reassociation);
}

Value createCollapseShapeOp(PatternRewriter &rewriter, Location loc,
                            Value collapseSrc, Type resultType,
                            SmallVector<SmallVector<int64_t, 2>> collapseDims,
                            bool isPureTensor) {
  if (isPureTensor) {
    return rewriter.create<tensor::CollapseShapeOp>(loc, resultType,
                                                    collapseSrc, collapseDims);
  }
  return rewriter.create<memref::CollapseShapeOp>(loc, resultType, collapseSrc,
                                                  collapseDims);
}

Value createEmptyOpWithTargetElemType(
    OpBuilder &builder, Location loc, Value source, Type targetElemType,
    std::optional<MemRefLayoutAttrInterface> layout) {
  auto shapedType = cast<ShapedType>(source.getType());
  ArrayRef<int64_t> staticShapes = shapedType.getShape();
  SmallVector<Value, 2> dynamicSizes;
  if (isa<TensorType>(shapedType)) {
    for (size_t i = 0; i < staticShapes.size(); ++i) {
      if (staticShapes[i] == ShapedType::kDynamic)
        dynamicSizes.push_back(builder.create<tensor::DimOp>(loc, source, i));
    }
    return builder.create<tensor::EmptyOp>(loc, staticShapes, targetElemType,
                                           dynamicSizes);
  }

  for (size_t i = 0; i < staticShapes.size(); ++i) {
    if (staticShapes[i] == ShapedType::kDynamic)
      dynamicSizes.push_back(builder.create<memref::DimOp>(loc, source, i));
  }
  auto origType = cast<MemRefType>(shapedType);
  auto newMemTy = MemRefType::get(staticShapes, targetElemType,
                                  layout.has_value() ? layout.value()
                                                     : origType.getLayout(),
                                  origType.getMemorySpace());
  return builder.create<memref::AllocOp>(loc, newMemTy, dynamicSizes);
}

Value createEmptyOp(OpBuilder &builder, Location loc, Value source) {
  return createEmptyOpWithTargetElemType(builder, loc, source,
                                         getElementTypeOrSelf(source));
}

Value brcOperand(OpBuilder &b, Location loc, Value scalarVal, Value brcInitVal,
                 bool registerBased) {
  Type brcInitType = brcInitVal.getType();
  const bool isTensorType = isa<TensorType>(brcInitType);

  if (registerBased) {
    // Extract 0-D shaped scalar (e.g. tensor<i16>) to scalar i16 so vbrc is
    // valid.
    if (isa<ShapedType>(scalarVal.getType())) {
      scalarVal =
          b.create<tensor::ExtractOp>(loc, scalarVal, ArrayRef<Value>{});
    }
  }

  auto resultTypeRange = isTensorType ? TypeRange(brcInitVal) : TypeRange();
  auto vbrcOp =
      b.create<hivm::VBrcOp>(loc, resultTypeRange, scalarVal, brcInitVal,
                             b.getDenseI64ArrayAttr(ArrayRef<int64_t>{}));
  return isTensorType ? vbrcOp.getResult()[0] : brcInitVal;
}

bool isScalarOperand(Value val, bool registerBased) {
  Type type = val.getType();
  return type.isIntOrFloat() ||
         (registerBased &&
          (isa<IndexType>(type) ||
           (isa<ShapedType>(type) && cast<ShapedType>(type).getRank() == 0)));
}

namespace {

void getInvalidScalarOperands(hivm::HIVMStructuredOp *hivmOp,
                              SmallVector<size_t> &scalarOperands,
                              bool registerBased) {
  Operation *op = hivmOp->getOperation();
  if (auto *vsubOp = dyn_cast<hivm::VSubOp>(hivmOp)) {
    Type scalarSrc0Type = vsubOp->getSrc()[0].getType();
    if (scalarSrc0Type.isIntOrFloat()) {
      scalarOperands.push_back(0);
      return;
    }
  }
  if (auto *vdivOp = dyn_cast<hivm::VDivOp>(hivmOp)) {
    Type scalarSrc0Type = vdivOp->getSrc()[0].getType();
    if (scalarSrc0Type.isIntOrFloat()) {
      scalarOperands.push_back(0);
      return;
    }
  }
  for (size_t idx = 0; idx + 1 < op->getNumOperands(); ++idx) {
    Value oprd = op->getOperand(idx);
    if (isScalarOperand(oprd, registerBased) &&
        hivmOp->isVectorOnlyOperand(idx)) {
      scalarOperands.push_back(idx);
    }
  }
}

void convertInvalidScalarOperandByBrc(
    Operation *op, SmallVector<size_t> &invalidScalarOperands,
    PatternRewriter &rewriter, bool registerBased) {
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(op);
  Value dstVal = op->getOperand(op->getNumOperands() - 1);

  if (registerBased) {
    auto dstShapedType = dyn_cast<ShapedType>(dstVal.getType());
    Type dstElementType = dstShapedType.getElementType();
    for (size_t invalidIdx : invalidScalarOperands) {
      Value operand = op->getOperand(invalidIdx);
      Type srcType = operand.getType();
      if (auto srcShapedType = dyn_cast<ShapedType>(srcType))
        srcType = srcShapedType.getElementType();
      Value brcResult = (dstElementType == srcType)
                            ? createEmptyOp(rewriter, op->getLoc(), dstVal)
                            : createEmptyOpWithTargetElemType(
                                  rewriter, op->getLoc(), dstVal, srcType);
      Value newOperand =
          brcOperand(rewriter, op->getLoc(), operand, brcResult, registerBased);
      rewriter.modifyOpInPlace(
          op, [&]() { op->setOperand(invalidIdx, newOperand); });
    }
    return;
  }

  for (size_t invalidIdx : invalidScalarOperands) {
    Value scalarOperand = op->getOperand(invalidIdx);
    Type scalarElemTy = scalarOperand.getType();
    Value empty = createEmptyOpWithTargetElemType(
        rewriter, op->getLoc(), dstVal, scalarElemTy, std::nullopt);
    Value newOperand =
        brcOperand(rewriter, op->getLoc(), scalarOperand, empty, registerBased);
    rewriter.modifyOpInPlace(op,
                             [&]() { op->setOperand(invalidIdx, newOperand); });
  }
}

LogicalResult tryConvertInvalidScalarOperandByCommutative(
    hivm::HIVMStructuredOp *hivmOp, SmallVector<size_t> &invalidScalarOperands,
    PatternRewriter &rewriter, bool registerBased) {
  Operation *op = hivmOp->getOperation();
  if (!op->hasTrait<OpTrait::CommutativeOpTrait>())
    return failure();

  for (int64_t idx = 0; idx < hivmOp->getNumDpsInputs(); ++idx) {
    if (invalidScalarOperands.empty())
      return success();

    Value operand = hivmOp->getDpsInputOperand(idx)->get();
    if (isScalarOperand(operand, registerBased) ||
        hivmOp->isVectorOnlyOperand(idx)) {
      continue;
    }

    size_t invalidOperandIdx = invalidScalarOperands.back();
    invalidScalarOperands.pop_back();
    Value scalarOperand = op->getOperand(invalidOperandIdx);
    rewriter.modifyOpInPlace(op, [&]() {
      op->setOperand(invalidOperandIdx, operand);
      op->setOperand(idx, scalarOperand);
    });
  }

  return invalidScalarOperands.empty() ? success() : failure();
}

bool isZeroOrEmptyTensor(Value val) {
  if (val.getDefiningOp<tensor::EmptyOp>())
    return true;

  auto linalgFill = val.getDefiningOp<linalg::FillOp>();
  if (!linalgFill)
    return false;

  auto cstOp = linalgFill.getDpsInputOperand(0)
                   ->get()
                   .getDefiningOp<arith::ConstantOp>();
  if (!cstOp)
    return false;

  if (auto intAttr = dyn_cast<IntegerAttr>(cstOp.getValue()))
    return intAttr.getValue().isZero();
  if (auto floatAttr = dyn_cast<FloatAttr>(cstOp.getValue()))
    return floatAttr.getValue().isZero() && !floatAttr.getValue().isNegative();
  return false;
}

} // namespace

void convertInvalidScalarOperands(Operation *op, PatternRewriter &rewriter,
                                  bool registerBased) {
  assert(isa<hivm::HIVMStructuredOp>(op));
  auto hivmOp = cast<hivm::HIVMStructuredOp>(op);
  SmallVector<size_t> scalarOperands;
  getInvalidScalarOperands(&hivmOp, scalarOperands, registerBased);
  if (scalarOperands.empty())
    return;
  if (succeeded(tryConvertInvalidScalarOperandByCommutative(
          &hivmOp, scalarOperands, rewriter, registerBased))) {
    return;
  }
  convertInvalidScalarOperandByBrc(op, scalarOperands, rewriter, registerBased);
}

std::optional<Operation *> getAnnotateOpWithAttr(Value v, StringRef name) {
  for (Operation *user : v.getUsers()) {
    if (auto markOp = dyn_cast<annotation::MarkOp>(user);
        markOp && markOp.isAnnotatedBy(name)) {
      return user;
    }
  }
  return std::nullopt;
}

SmallVector<Operation *> getAllAnnotateOpsWithAttr(Value v, StringRef name) {
  SmallVector<Operation *> result;
  for (Operation *user : v.getUsers()) {
    if (auto markOp = dyn_cast<annotation::MarkOp>(user);
        markOp && markOp.isAnnotatedBy(name)) {
      result.push_back(user);
    }
  }
  return result;
}

LogicalResult rejectForeignNumericAttrs(Operation *op,
                                        PatternRewriter &rewriter) {
  for (NamedAttribute namedAttr : op->getAttrs()) {
    StringRef attrName = namedAttr.getName().getValue();
    Attribute attrVal = namedAttr.getValue();

    if (attrName == "cast" && !isa<linalg::TypeFnAttr>(attrVal)) {
      return rewriter.notifyMatchFailure(
          op, "standard Linalg lowering cannot consume non-linalg 'cast' "
              "attribute");
    }
    if (attrName == "round_mode" || attrName == "unsigned_mode") {
      return rewriter.notifyMatchFailure(
          op, "standard Linalg lowering cannot consume legacy numeric "
              "attribute '" +
                  attrName.str() + "'");
    }
    if (attrName.starts_with("hfusion.") ||
        attrVal.getDialect().getNamespace() == "hfusion") {
      return rewriter.notifyMatchFailure(
          op, "standard Linalg lowering cannot consume HFusion attribute '" +
                  attrName.str() + "'");
    }
  }
  return success();
}

MmadInitConditionResult extractMmadInitCondition(Operation *matmulOp,
                                                 Value initTensor,
                                                 PatternRewriter &rewriter) {
  auto scopeOp = matmulOp->getParentOfType<scope::ScopeOp>();
  if (scopeOp && matmulOp->getNumResults() == 1 &&
      !scopeOp->hasAttr(hivm::MatmulLimitedInCubeAttr::name)) {
    SmallVector<std::pair<scf::ForOp, unsigned>> enclosingLoops;
    Value currentValue = initTensor;
    Operation *update = matmulOp;
    Value updatedAccumulator = matmulOp->getResult(0);
    bool traceableToZeroOrEmpty = false;

    while (true) {
      if (isZeroOrEmptyTensor(currentValue)) {
        traceableToZeroOrEmpty = true;
        break;
      }

      auto blockArg = dyn_cast<BlockArgument>(currentValue);
      if (!blockArg)
        break;

      auto scfForOp =
          dyn_cast_if_present<scf::ForOp>(blockArg.getOwner()->getParentOp());
      if (!scfForOp)
        break;

      // The first loop iteration is the first matrix update only for an
      // unconditional recurrence. A branch may forward the old accumulator,
      // and an intervening computation may replace the yielded value.
      auto *iterArgOperand = scfForOp.getTiedLoopInit(blockArg);
      auto *yielded = scfForOp.getTiedLoopYieldedValue(blockArg);
      if (!iterArgOperand || !yielded || yielded->get() != updatedAccumulator ||
          update->getBlock() != scfForOp.getBody() || !blockArg.hasOneUse() ||
          *blockArg.getUsers().begin() != update)
        break;

      enclosingLoops.emplace_back(scfForOp, iterArgOperand->getOperandNumber());
      update = scfForOp;
      updatedAccumulator = scfForOp.getTiedLoopResult(blockArg);
      currentValue = iterArgOperand->get();
    }

    if (traceableToZeroOrEmpty) {
      Location loc = matmulOp->getLoc();
      Value initCond = rewriter.create<arith::ConstantIntOp>(loc, 1, 1);
      for (auto [scfForOp, _] : enclosingLoops) {
        Value isFirstIter = rewriter.create<arith::CmpIOp>(
            loc, arith::CmpIPredicate::eq, scfForOp.getLowerBound(),
            scfForOp.getInductionVar());
        initCond = rewriter.create<arith::AndIOp>(loc, initCond, isFirstIter);
      }

      const bool usedInLoop = !enclosingLoops.empty();
      Value newInitResult = currentValue;
      if (auto fill = currentValue.getDefiningOp<linalg::FillOp>()) {
        // A zero-trip loop returns its iter operand directly. Keep the fill
        // there unless every enclosing loop has at least one iteration.
        bool loopsExecute =
            llvm::all_of(enclosingLoops, [](const auto &enclosing) {
              scf::ForOp loop = enclosing.first;
              auto lb = getConstantIntValue(loop.getLowerBound());
              auto ub = getConstantIntValue(loop.getUpperBound());
              return lb && ub && *lb < *ub;
            });
        if (loopsExecute)
          newInitResult = fill.getDpsInitOperand(0)->get();
      }
      if (usedInLoop) {
        scf::ForOp outermostFor = enclosingLoops.back().first;
        unsigned iterArgIdx = enclosingLoops.back().second;
        rewriter.modifyOpInPlace(outermostFor, [&]() {
          outermostFor->setOperand(iterArgIdx, newInitResult);
        });
        return {initCond, initTensor};
      }
      return {initCond, newInitResult};
    }
  }

  Value falseCond =
      rewriter.create<arith::ConstantIntOp>(matmulOp->getLoc(), 0, 1);
  return {falseCond, initTensor};
}

} // namespace bishengir::to_hivm
