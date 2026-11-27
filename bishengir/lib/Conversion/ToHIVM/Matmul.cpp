//===- Matmul.cpp - Standard Linalg to HIVM matmul conversion ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Conversion/Compute/ScalarLoops.h"
#include "bishengir/Conversion/ToHIVM/DeviceMapping.h"
#include "bishengir/Conversion/ToHIVM/Utils.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/SmallBitVector.h"

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/Support/ErrorHandling.h"

#include <optional>
#include <type_traits>

using namespace mlir;
using namespace bishengir::to_hivm;

namespace {

constexpr llvm::StringLiteral kPostVectorFuncTagName = "post_vector_func";
constexpr llvm::StringLiteral kPostVectorFuncArgsTagName =
    "post_vector_func_args";

bool hasUnsupportedUnsignedIntCast(Operation *op, Value lhs, Value rhs) {
  auto castAttr = op->getAttrOfType<linalg::TypeFnAttr>("cast");
  if (!castAttr || castAttr.getValue() != linalg::TypeFn::cast_unsigned)
    return false;
  return getElementTypeOrSelf(lhs.getType()).isSignlessInteger() ||
         getElementTypeOrSelf(rhs.getType()).isSignlessInteger();
}

Value stripUnrealizedConversionCast(Value v) {
  while (auto castOp = v.getDefiningOp<UnrealizedConversionCastOp>()) {
    if (castOp->getNumOperands() != 1)
      break;
    v = castOp->getOperand(0);
  }
  return v;
}

std::optional<Value> getTrailingAxisTransposeInput(Value v) {
  auto l1TransposeOp = v.getDefiningOp<linalg::TransposeOp>();
  if (!l1TransposeOp)
    return std::nullopt;

  auto perm = l1TransposeOp.getPermutation();
  const int rank = static_cast<int>(perm.size());
  if (rank < 2)
    return std::nullopt;
  for (int i = 0; i < rank - 2; ++i)
    if (perm[i] != i)
      return std::nullopt;
  if (perm[rank - 1] == rank - 2 && perm[rank - 2] == rank - 1)
    return l1TransposeOp.getInput();
  return std::nullopt;
}

// Some adapter versions serialize maps on the named operation. The LLVM 19
// named-op accessor only reads its internal cache and otherwise uses defaults.
static FailureOr<SmallVector<AffineMap>> getMatmulMaps(linalg::LinalgOp op) {
  Attribute raw = op->getAttr("indexing_maps");
  if (!raw)
    return op.getIndexingMapsArray();
  auto attrs = dyn_cast<ArrayAttr>(raw);
  if (!attrs || attrs.size() != op->getNumOperands())
    return failure();
  SmallVector<AffineMap> maps;
  unsigned loops = op.getNumLoops();
  llvm::SmallBitVector covered(loops);
  SmallVector<int64_t> sizes(loops, ShapedType::kDynamic);
  for (auto [operand, attr] : llvm::zip_equal(op->getOperands(), attrs)) {
    auto mapAttr = dyn_cast<AffineMapAttr>(attr);
    auto shape = dyn_cast<ShapedType>(operand.getType());
    if (!mapAttr || !shape || !shape.hasRank())
      return failure();
    AffineMap map = mapAttr.getValue();
    if (map.getNumDims() != loops || map.getNumSymbols() ||
        map.getNumResults() != static_cast<unsigned>(shape.getRank()) ||
        !map.isProjectedPermutation())
      return failure();
    for (auto [i, expr] : llvm::enumerate(map.getResults())) {
      unsigned d = cast<AffineDimExpr>(expr).getPosition();
      covered.set(d);
      int64_t extent = shape.getDimSize(i);
      if (!ShapedType::isDynamic(extent)) {
        if (!ShapedType::isDynamic(sizes[d]) && sizes[d] != extent)
          return failure();
        sizes[d] = extent;
      }
    }
    maps.push_back(map);
  }
  if (!covered.all())
    return failure();
  return maps;
}

// Keep the same maps and region in scalar lowering, including on LLVM
// revisions whose named operation ignores an explicitly serialized map.
static LogicalResult lowerMatmulToScalar(linalg::LinalgOp op,
                                         ArrayRef<AffineMap> maps,
                                         PatternRewriter &rewriter) {
  if (!op->hasAttr("indexing_maps"))
    return bishengir::compute::lowerToScalarLoops(op, rewriter);
  auto generic = rewriter.create<linalg::GenericOp>(
      op.getLoc(), op->getResultTypes(), op.getDpsInputs(), op.getDpsInits(),
      maps, op.getIteratorTypesArray());
  IRMapping mapping;
  rewriter.cloneRegionBefore(op->getRegion(0), generic.getRegion(),
                             generic.getRegion().end(), mapping);
  rewriter.replaceOp(op, generic.getResults());
  return success();
}

// A projected map may transpose the matrix axes; broadcasts and output
// permutations need different code. Decode the actual maps before lowering.
template <typename OpTy>
static FailureOr<std::pair<bool, bool>>
getMatmulTransposes(OpTy op, ArrayRef<AffineMap> maps) {
  if (maps.size() != 3)
    return failure();
  bool batched = isa<linalg::BatchMatmulOp>(op.getOperation());
  unsigned batch = batched ? 1 : 0;
  MLIRContext *ctx = op.getContext();
  auto matrix = [&](unsigned row, unsigned col) {
    SmallVector<AffineExpr> dims;
    if (batched)
      dims.push_back(getAffineDimExpr(0, ctx));
    dims.push_back(getAffineDimExpr(row + batch, ctx));
    dims.push_back(getAffineDimExpr(col + batch, ctx));
    return AffineMap::get(3 + batch, 0, dims, ctx);
  };
  if (maps[2] != matrix(0, 1) ||
      (maps[0] != matrix(0, 2) && maps[0] != matrix(2, 0)) ||
      (maps[1] != matrix(2, 1) && maps[1] != matrix(1, 2)))
    return failure();
  return std::make_pair(maps[0] == matrix(2, 0), maps[1] == matrix(1, 2));
}

template <typename T> struct MadLikeMapping {
  using HIVMOp = hivm::MmadL1Op;
};

template <> struct MadLikeMapping<linalg::BatchMatmulOp> {
  using HIVMOp = hivm::BatchMmadL1Op;
};

template <typename T>
class FuseLinalgOpsToMmadL1LikeOp : public OpRewritePattern<T> {
public:
  using HIVMOp = typename MadLikeMapping<T>::HIVMOp;

  FuseLinalgOpsToMmadL1LikeOp(MLIRContext *ctx, bool registerBased)
      : OpRewritePattern<T>(ctx), registerBased(registerBased) {}

  LogicalResult matchAndRewrite(T op,
                                PatternRewriter &rewriter) const override {
    if (failed(rejectForeignNumericAttrs(op, rewriter)))
      return failure();
    auto maps = getMatmulMaps(op);
    if (failed(maps))
      return op.emitOpError("invalid explicit matrix indexing maps");

    Value mmadL0C = op.getDpsInitOperand(0)->get();
    Value mmadL1A = op.getDpsInputOperand(0)->get();
    Value mmadL1B = op.getDpsInputOperand(1)->get();
    auto transposes = getMatmulTransposes(op, *maps);
    Type aType = getElementTypeOrSelf(mmadL1A);
    Type accType = getElementTypeOrSelf(mmadL0C);
    if (failed(transposes) || !op.hasPureTensorSemantics() ||
        aType != getElementTypeOrSelf(mmadL1B) || !aType.isIntOrFloat() ||
        (!accType.isF32() && !accType.isSignlessInteger(32)) ||
        hasUnsupportedUnsignedIntCast(op, mmadL1A, mmadL1B) ||
        !bishengir::compute::hasCanonicalScalarBody(op))
      return lowerMatmulToScalar(op, *maps, rewriter);

    auto [transposeA, transposeB] = *transposes;
    bool enableHF32 = false;
    bool wasI4ToI8Conversion = false;

    if (auto strAttr =
            op->template getAttrOfType<StringAttr>("input_precision");
        strAttr && strAttr.getValue() == "hf32") {
      enableHF32 = true;
    }

    // On register-based architectures, transpose absorption is deferred to
    // NormalizeMatmul; on memory-based architectures, fold trailing-axis
    // linalg.transpose directly into a_transpose/b_transpose.
    if (!registerBased) {
      mmadL1A = stripUnrealizedConversionCast(mmadL1A);
      if (auto l1ATransposeInput = getTrailingAxisTransposeInput(mmadL1A)) {
        transposeA = !transposeA;
        mmadL1A = *l1ATransposeInput;
      }

      mmadL1B = stripUnrealizedConversionCast(mmadL1B);
      if (auto l1BTransposeInput = getTrailingAxisTransposeInput(mmadL1B)) {
        transposeB = !transposeB;
        mmadL1B = *l1BTransposeInput;
      }

      if (getAnnotateOpWithAttr(op.getResult(0), "enable_i4").has_value())
        wasI4ToI8Conversion = true;
    }

    MmadInitConditionResult initInfo =
        extractMmadInitCondition(op, mmadL0C, rewriter);
    Value constZero = rewriter.create<arith::ConstantIndexOp>(op.getLoc(), 0);
    UnitAttr transposeAAttr = transposeA ? rewriter.getUnitAttr() : UnitAttr();
    UnitAttr transposeBAttr = transposeB ? rewriter.getUnitAttr() : UnitAttr();
    UnitAttr enableHF32Attr = enableHF32 ? rewriter.getUnitAttr() : UnitAttr();

    Operation *newOp = nullptr;
    if (registerBased) {
      newOp = rewriter
                  .template create<HIVMOp>(
                      op.getLoc(), op->getResultTypes(), mmadL1A, mmadL1B,
                      initInfo.initCondition, constZero, constZero, constZero,
                      initInfo.updatedInit, Value{}, transposeAAttr,
                      transposeBAttr, enableHF32Attr)
                  .getOperation();
    } else {
      UnitAttr enableI4Attr =
          wasI4ToI8Conversion ? rewriter.getUnitAttr() : UnitAttr();
      newOp = rewriter
                  .template create<HIVMOp>(
                      op.getLoc(), op->getResultTypes(), mmadL1A, mmadL1B,
                      initInfo.initCondition, constZero, constZero, constZero,
                      initInfo.updatedInit, Value{}, transposeAAttr,
                      transposeBAttr, enableHF32Attr, enableI4Attr)
                  .getOperation();
    }

    rewriter.replaceOp(op, newOp->getResults());
    return success();
  }

private:
  const bool registerBased;
};

template <typename SrcOp>
struct LinalgMatmulOpToHIVMMatmulOp : public OpRewritePattern<SrcOp> {
  using OpRewritePattern<SrcOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(SrcOp op,
                                PatternRewriter &rewriter) const override {
    if (failed(rejectForeignNumericAttrs(op, rewriter)))
      return failure();

    OpBuilder::InsertionGuard guard(rewriter);
    Value operand1 = op.getOperand(0);
    Value operand2 = op.getOperand(1);
    Value result = op.getOperand(2);

    auto maps = getMatmulMaps(op);
    if (failed(maps))
      return op.emitOpError("invalid explicit matrix indexing maps");
    auto transposes = getMatmulTransposes(op, *maps);
    if (failed(transposes) ||
        hasUnsupportedUnsignedIntCast(op, operand1, operand2) ||
        !getElementTypeOrSelf(operand1).isIntOrFloat() ||
        !getElementTypeOrSelf(operand2).isIntOrFloat() ||
        !getElementTypeOrSelf(result).isIntOrFloat() ||
        !bishengir::compute::hasCanonicalScalarBody(op))
      return lowerMatmulToScalar(op, *maps, rewriter);
    UnitAttr transposeAAttr =
        transposes->first ? rewriter.getUnitAttr() : UnitAttr{};
    UnitAttr transposeBAttr =
        transposes->second ? rewriter.getUnitAttr() : UnitAttr{};

    if (op.hasPureBufferSemantics()) {
      rewriter.replaceOpWithNewOp<hivm::MatmulOp>(
          op, /*result=*/op->getResultTypes(), /*a=*/operand1, /*b=*/operand2,
          /*c=*/result, /*aTranspose=*/transposeAAttr,
          /*bTranspose=*/transposeBAttr);
      return success();
    }
    if (!op.hasPureTensorSemantics()) {
      return rewriter.notifyMatchFailure(
          op, "matmul op requires pure buffer or pure tensor semantics");
    }

    SmallVector<std::pair<func::CallOp, func::FuncOp>> dummyOps;
    if (func::FuncOp func = op->template getParentOfType<func::FuncOp>()) {
      if (ModuleOp mod = func->getParentOfType<ModuleOp>()) {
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
      newOp = rewriter.replaceOpWithNewOp<hivm::MatmulOp>(
          op, /*result=*/TypeRange{result.getType()}, /*a=*/operand1,
          /*b=*/operand2, /*c=*/result, tilingParams, /*bias=*/Value{},
          /*descale=*/Value{}, /*aTranspose=*/transposeAAttr,
          /*bTranspose=*/transposeBAttr,
          /*descaleMode=*/hivm::DescaleModeAttr{});
    } else {
      rewriter.setInsertionPointAfter(dummyOps.back().first);
      newOp = rewriter.replaceOpWithNewOp<hivm::MixMatmulOp>(
          dummyOps.back().first, /*result=*/TypeRange{result.getType()},
          /*a=*/operand1, /*b=*/operand2, /*c=*/result,
          /*postVecFuncIns=*/postVecIns, workspaceIns, tilingParams,
          /*commParams=*/Value{}, /*bias=*/Value{}, /*descale=*/Value{},
          /*aTranspose=*/transposeAAttr, /*bTranspose=*/transposeBAttr,
          /*descaleMode=*/hivm::DescaleModeAttr{});
      rewriter.eraseOp(op);
    }

    if (postVAttr)
      newOp->setAttr(kPostVectorFuncTagName, postVAttr);
    return success();
  }
};

// The core operation is rank two. Keep the batch loop and the
// accumulator of a standard batched contraction when the caller requests it.
struct BatchCoreMapping : OpRewritePattern<linalg::BatchMatmulOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(linalg::BatchMatmulOp op,
                                PatternRewriter &rewriter) const override {
    if (failed(rejectForeignNumericAttrs(op, rewriter)))
      return failure();
    auto maps = getMatmulMaps(op);
    if (failed(maps))
      return op.emitOpError("invalid explicit matrix indexing maps");
    return lowerMatmulToScalar(op, *maps, rewriter);
  }
};

} // namespace

void bishengir::to_hivm::populateLinalgMatmulPatterns(
    RewritePatternSet &patterns, DeviceMappingOptions options) {
  MLIRContext *context = patterns.getContext();
  if (options.matmul == MatmulMapping::MacroInstruction) {
    patterns.add<FuseLinalgOpsToMmadL1LikeOp<linalg::MatmulOp>,
                 FuseLinalgOpsToMmadL1LikeOp<linalg::MatmulTransposeAOp>,
                 FuseLinalgOpsToMmadL1LikeOp<linalg::MatmulTransposeBOp>,
                 FuseLinalgOpsToMmadL1LikeOp<linalg::BatchMatmulOp>>(
        context, options.registerBased);
  } else {
    patterns.add<BatchCoreMapping>(context);
    patterns.add<LinalgMatmulOpToHIVMMatmulOp<linalg::MatmulOp>,
                 LinalgMatmulOpToHIVMMatmulOp<linalg::MatmulTransposeAOp>,
                 LinalgMatmulOpToHIVMMatmulOp<linalg::MatmulTransposeBOp>>(
        context);
  }
}
