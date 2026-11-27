//===- Reduction.cpp - Standard Linalg to HIVM reduction --------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Conversion/Compute/ScalarLoops.h"
#include "bishengir/Conversion/Compute/TensorCompute.h"
#include "bishengir/Conversion/ToHIVM/DeviceMapping.h"
#include "bishengir/Conversion/ToHIVM/Utils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/TypeSwitch.h"

#include "bishengir/Dialect/HIVM/IR/HIVM.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/TypeUtilities.h"

using namespace mlir;
using namespace bishengir::to_hivm;

namespace {

struct ReductionKindInfo {
  hivm::ReduceOperation kind;
  bool unsignedSrc = false;
  bool maskNaNs = false;
};

FailureOr<ReductionKindInfo>
classifyLinalgReduceCombiner(linalg::ReduceOp reduceOp, bool registerBased,
                             PatternRewriter &rewriter) {
  Block &body = reduceOp.getCombiner().front();
  if (body.getNumArguments() != 2)
    return rewriter.notifyMatchFailure(reduceOp,
                                       "expected 2 combiner block arguments");

  // Require an exact single binary combiner op followed by linalg.yield so
  // mixed-precision casts or multi-op bodies are never silently dropped.
  if (std::distance(body.begin(), body.end()) != 2) {
    return rewriter.notifyMatchFailure(
        reduceOp, "multi-op or mixed-precision linalg.reduce combiner is not "
                  "supported by hivm.hir.vreduce");
  }

  auto yieldOp = dyn_cast<linalg::YieldOp>(body.getTerminator());
  if (!yieldOp || yieldOp.getValues().size() != 1)
    return rewriter.notifyMatchFailure(reduceOp,
                                       "expected single-value linalg.yield");

  Operation *bodyOp = yieldOp.getValues()[0].getDefiningOp();
  if (!bodyOp || bodyOp->getBlock() != &body || bodyOp->getNumOperands() != 2) {
    return rewriter.notifyMatchFailure(reduceOp,
                                       "expected single binary combiner op");
  }

  Value arg0 = body.getArgument(0);
  Value arg1 = body.getArgument(1);
  Value lhs = bodyOp->getOperand(0);
  Value rhs = bodyOp->getOperand(1);
  if (!((lhs == arg0 && rhs == arg1) || (lhs == arg1 && rhs == arg0))) {
    return rewriter.notifyMatchFailure(
        reduceOp, "combiner op must directly combine input and accumulator");
  }

  Type elemType = getElementTypeOrSelf(reduceOp.getInputs()[0].getType());

  if (isa<arith::AddFOp, arith::AddIOp>(bodyOp))
    return ReductionKindInfo{hivm::ReduceOperation::sum, false};
  if (isa<arith::XOrIOp>(bodyOp))
    return ReductionKindInfo{hivm::ReduceOperation::xori, false};
  if (isa<arith::OrIOp>(bodyOp)) {
    return ReductionKindInfo{elemType.isInteger(1) ? hivm::ReduceOperation::any
                                                   : hivm::ReduceOperation::ori,
                             false};
  }
  if (isa<arith::AndIOp>(bodyOp)) {
    return ReductionKindInfo{elemType.isInteger(1)
                                 ? hivm::ReduceOperation::all
                                 : hivm::ReduceOperation::andi,
                             false};
  }
  if (isa<arith::MulFOp, arith::MulIOp>(bodyOp))
    return ReductionKindInfo{hivm::ReduceOperation::prod, false};
  // For maxnum/minnum, a single NaN loses to every numeric operand.
  // A known +/-infinity initial value also determines an all-NaN row.
  const bool noNaNs =
      llvm::TypeSwitch<Operation *, bool>(bodyOp)
          .Case<arith::MaxNumFOp, arith::MinNumFOp>([](auto op) {
            return arith::bitEnumContainsAll(op.getFastmath(),
                                             arith::FastMathFlags::nnan);
          })
          .Default(false);
  if (isa<arith::MaximumFOp, arith::MaxSIOp>(bodyOp) ||
      (noNaNs && isa<arith::MaxNumFOp>(bodyOp)))
    return ReductionKindInfo{hivm::ReduceOperation::max, false};
  if (isa<arith::MinimumFOp, arith::MinSIOp>(bodyOp) ||
      (noNaNs && isa<arith::MinNumFOp>(bodyOp)))
    return ReductionKindInfo{hivm::ReduceOperation::min, false};
  if (registerBased && reduceOp.hasPureTensorSemantics() &&
      (elemType.isF32() || elemType.isF16()) &&
      isa<arith::MaxNumFOp, arith::MinNumFOp>(bodyOp))
    return ReductionKindInfo{isa<arith::MaxNumFOp>(bodyOp)
                                 ? hivm::ReduceOperation::max
                                 : hivm::ReduceOperation::min,
                             /*unsignedSrc=*/false, /*maskNaNs=*/true};
  if (registerBased && isa<arith::MaxUIOp>(bodyOp))
    return ReductionKindInfo{hivm::ReduceOperation::max, elemType.isInteger()};
  if (registerBased && isa<arith::MinUIOp>(bodyOp))
    return ReductionKindInfo{hivm::ReduceOperation::min, elemType.isInteger()};

  return rewriter.notifyMatchFailure(
      reduceOp, "unsupported linalg.reduce combiner on selected target");
}

// A hardware reduction starts from its own identity. A block argument or a
// non-identity fill is observable even when a reduction dimension is empty.
static bool hasIdentityInit(linalg::ReduceOp op, ReductionKindInfo reduction) {
  Value init = op.getInits().front();
  if (init.getDefiningOp<tensor::EmptyOp>())
    return !reduction.maskNaNs;
  // An SSA tensor carries its defining fill. For a mutable buffer require
  // the full fill of this exact buffer immediately before this reduction:
  // an intervening store (including through a view) invalidates the proof.
  Operation *producer =
      op.hasPureBufferSemantics() ? op->getPrevNode() : init.getDefiningOp();
  Value scalar = init;
  if (auto fill = dyn_cast_if_present<linalg::FillOp>(producer)) {
    if (op.hasPureBufferSemantics() && fill.getDpsInitOperand(0)->get() != init)
      return false;
    scalar = fill.getDpsInputOperand(0)->get();
  } else if (auto broadcast = dyn_cast_if_present<hivm::VBrcOp>(producer)) {
    if (op.hasPureBufferSemantics() && broadcast.getDst() != init)
      return false;
    scalar = broadcast.getSrc();
  }
  auto constant = scalar.getDefiningOp<arith::ConstantOp>();
  auto identity = hivm::VReduceOp::getIdentity(
      getElementTypeOrSelf(init), reduction.kind, reduction.unsignedSrc);
  if (!constant || !identity)
    return false;
  Attribute value = constant.getValue();
  if (auto splat = dyn_cast<DenseElementsAttr>(value); splat && splat.isSplat())
    value = splat.getSplatValue<Attribute>();
  return value == identity;
}

static Value maskNaNsWithIdentity(PatternRewriter &rewriter, Location loc,
                                  Value input, hivm::ReduceOperation kind) {
  Value maskDst = createEmptyOpWithTargetElemType(rewriter, loc, input,
                                                  rewriter.getI1Type());
  Value mask =
      rewriter
          .create<hivm::VIsNanOp>(loc, TypeRange{maskDst.getType()},
                                  ValueRange{input}, ValueRange{maskDst},
                                  ArrayRef<int64_t>{}, ArrayRef<int64_t>{})
          .getResult()
          .front();
  auto identity =
      hivm::VReduceOp::getIdentity(getElementTypeOrSelf(input), kind, false);
  auto neutral = rewriter.create<arith::ConstantOp>(loc, identity);
  Value dst = createEmptyOp(rewriter, loc, input);
  Value splat = brcOperand(rewriter, loc, neutral, dst, /*registerBased=*/true);
  return rewriter
      .create<hivm::VSelOp>(loc, TypeRange{dst.getType()},
                            ValueRange{mask, splat, input}, ValueRange{dst},
                            Value{}, rewriter.getDenseI64ArrayAttr({}),
                            rewriter.getDenseI64ArrayAttr({}))
      .getResults()
      .front();
}

/// The Triton argmin/argmax adapter supplies an uninitialized value/index
/// destination. Seed it with the first *actual* input pair. The scalar body
/// then preserves the source tie break, signedness, NaNs and index values.
static LogicalResult lowerIndexedReduction(linalg::ReduceOp op,
                                           PatternRewriter &rewriter) {
  auto mode = op->getAttrOfType<StringAttr>("reduce_mode");
  auto inputs = op.getInputs();
  auto inits = op.getInits();
  if (!mode || (mode != "min_with_index" && mode != "max_with_index") ||
      inputs.size() != 2 || inits.size() != 2 || op.getDimensions().size() != 1)
    return op.emitOpError("unsupported indexed reduction contract");
  auto isEmpty = [](Value v) { return v.getDefiningOp<tensor::EmptyOp>(); };
  bool seedFromInput =
      op->hasAttrOfType<UnitAttr>(bishengir::compute::kSeedFromFirstInput);
  if (!op.hasPureTensorSemantics() ||
      (!seedFromInput && llvm::none_of(inits, isEmpty)))
    return bishengir::compute::lowerToScalarLoops(op, rewriter);
  if ((!seedFromInput && !llvm::all_of(inits, isEmpty)) ||
      getElementTypeOrSelf(inputs[0]) != getElementTypeOrSelf(inits[0]) ||
      getElementTypeOrSelf(inputs[1]) != getElementTypeOrSelf(inits[1]))
    return op.emitOpError(
        "expected paired, type-matched value and index destinations");

  auto source = cast<RankedTensorType>(inputs[0].getType());
  int64_t axis = op.getDimensions().front();
  Location loc = op.getLoc();
  Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
  Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
  SmallVector<Value> upper;
  Value extent;
  for (int64_t dim = 0; dim < source.getRank(); ++dim) {
    auto size = rewriter.createOrFold<tensor::DimOp>(loc, inputs[0], dim);
    if (dim == axis)
      extent = size;
    else
      upper.push_back(size);
  }
  auto emitNonempty = [&](OpBuilder &b, Location point) {
    auto nest = scf::buildLoopNest(
        b, point, SmallVector<Value>(upper.size(), zero), upper,
        SmallVector<Value>(upper.size(), one), inits,
        [&](OpBuilder &b, Location p, ValueRange outer,
            ValueRange destinations) -> scf::ValueVector {
          auto indices = llvm::to_vector(outer);
          indices.insert(indices.begin() + axis, zero);
          auto readPair = [&](OpBuilder &inner, Location loc) {
            return llvm::map_to_vector(inputs, [&](Value input) -> Value {
              return inner.create<tensor::ExtractOp>(loc, input, indices);
            });
          };
          SmallVector<Value> first = readPair(b, p);
          auto fold = b.create<scf::ForOp>(
              p, one, extent, one, first,
              [&](OpBuilder &inner, Location loc, Value iv,
                  ValueRange previous) {
                indices[axis] = iv;
                SmallVector<Value> args = readPair(inner, loc);
                llvm::append_range(args, previous);
                auto result = bishengir::compute::inlineScalarBody(
                    inner, op, args, indices);
                inner.create<scf::YieldOp>(loc, result);
              });
          scf::ValueVector outputs;
          for (auto [value, dest] :
               llvm::zip_equal(fold.getResults(), destinations))
            outputs.push_back(
                b.create<tensor::InsertOp>(p, value, dest, outer));
          return outputs;
        });
    return nest.results;
  };
  if (source.isDynamicDim(axis)) {
    auto condition = rewriter.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::ne, extent, zero);
    auto guarded = rewriter.create<scf::IfOp>(
        loc, condition,
        [&](OpBuilder &b, Location p) {
          b.create<scf::YieldOp>(p, emitNonempty(b, p));
        },
        [&](OpBuilder &b, Location p) { b.create<scf::YieldOp>(p, inits); });
    rewriter.replaceOp(op, guarded.getResults());
  } else if (source.getDimSize(axis) == 0) {
    rewriter.replaceOp(op, inits);
  } else {
    rewriter.replaceOp(op, emitNonempty(rewriter, loc));
  }
  return success();
}

struct LinalgReduceOpToHIVM : public OpRewritePattern<linalg::ReduceOp> {
  LinalgReduceOpToHIVM(MLIRContext *ctx, bool registerBased)
      : OpRewritePattern<linalg::ReduceOp>(ctx), registerBased(registerBased) {}

  LogicalResult matchAndRewrite(linalg::ReduceOp reduceOp,
                                PatternRewriter &rewriter) const override {
    if (failed(rejectForeignNumericAttrs(reduceOp, rewriter)))
      return failure();

    auto inputs = reduceOp.getInputs();
    auto inits = reduceOp.getInits();
    if (reduceOp->hasAttr("reduce_mode"))
      return lowerIndexedReduction(reduceOp, rewriter);
    if (inputs.size() != 1 || inits.size() != 1)
      return bishengir::compute::lowerToScalarLoops(reduceOp, rewriter);

    const bool hasPureTensor = reduceOp.hasPureTensorSemantics();
    const bool hasPureBuffer = reduceOp.hasPureBufferSemantics();
    if (!hasPureTensor && !hasPureBuffer) {
      return rewriter.notifyMatchFailure(
          reduceOp, "linalg.reduce requires pure tensor or buffer semantics");
    }

    Type inElemTy = getElementTypeOrSelf(inputs[0].getType());
    Type initElemTy = getElementTypeOrSelf(inits[0].getType());
    if (inElemTy != initElemTy)
      return bishengir::compute::lowerToScalarLoops(reduceOp, rewriter);
    auto kindInfo =
        classifyLinalgReduceCombiner(reduceOp, registerBased, rewriter);
    if (failed(kindInfo))
      return bishengir::compute::lowerToScalarLoops(reduceOp, rewriter);
    auto inputType = cast<ShapedType>(inputs.front().getType());
    if (llvm::any_of(reduceOp.getDimensions(), [&](int64_t dim) {
          return inputType.getDimSize(dim) == 0;
        })) {
      if (hasPureTensor)
        rewriter.replaceOp(reduceOp, inits.front());
      else
        rewriter.eraseOp(reduceOp);
      return success();
    }
    if (!hasIdentityInit(reduceOp, *kindInfo) ||
        llvm::any_of(reduceOp.getDimensions(), [&](int64_t dim) {
          return inputType.isDynamicDim(dim);
        })) {
      return bishengir::compute::lowerToScalarLoops(reduceOp, rewriter);
    }

    auto *ctx = rewriter.getContext();
    auto targetExpandShapeType = cast<ShapedType>(inputs[0].getType());
    Value expandedInit = createExpandShapeOp(
        rewriter, reduceOp.getLoc(), inits[0], reduceOp.getDimensions(),
        targetExpandShapeType, hasPureBuffer);

    SmallVector<Type> resTypeVec;
    if (hasPureTensor)
      resTypeVec.push_back(expandedInit.getType());

    Value input = inputs.front();
    if (kindInfo->maskNaNs)
      input = maskNaNsWithIdentity(rewriter, reduceOp.getLoc(), input,
                                   kindInfo->kind);
    auto reduceOpAttr = hivm::ReduceOpAttr::get(ctx, kindInfo->kind);
    hivm::VReduceOp hivmOp =
        registerBased ? rewriter.create<hivm::VReduceOp>(
                            reduceOp.getLoc(), TypeRange(resTypeVec), input,
                            ValueRange{expandedInit}, reduceOpAttr,
                            BoolAttr::get(ctx, kindInfo->unsignedSrc),
                            BoolAttr{}, reduceOp.getDimensionsAttr())
                      : rewriter.create<hivm::VReduceOp>(
                            reduceOp.getLoc(), TypeRange(resTypeVec), input,
                            ValueRange{expandedInit}, reduceOpAttr,
                            reduceOp.getDimensionsAttr(), Value{});

    if (registerBased && reduceOp->hasAttr("already_initialize_init")) {
      hivmOp->setDiscardableAttr("already_initialize_init", UnitAttr::get(ctx));
    }

    Value collapseSrc =
        hasPureTensor ? hivmOp.getResult()[0] : hivmOp.getDstValue();
    int64_t outRank = cast<ShapedType>(inits[0].getType()).getRank();
    if (outRank != 0)
      outRank = cast<ShapedType>(collapseSrc.getType()).getRank();
    auto reassociation = getReAssociation(reduceOp.getDimensions(), outRank);

    Value collapsed =
        createCollapseShapeOp(rewriter, reduceOp.getLoc(), collapseSrc,
                              inits[0].getType(), reassociation, hasPureTensor);

    if (hasPureTensor)
      rewriter.replaceOp(reduceOp, ValueRange{collapsed});
    else
      rewriter.eraseOp(reduceOp);
    return success();
  }

private:
  const bool registerBased;
};

} // namespace

void bishengir::to_hivm::populateLinalgReductionPatterns(
    RewritePatternSet &patterns, DeviceMappingOptions options) {
  patterns.add<LinalgReduceOpToHIVM>(patterns.getContext(),
                                     options.registerBased);
}
