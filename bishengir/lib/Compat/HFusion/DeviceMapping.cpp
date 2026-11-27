//===- DeviceMapping.cpp - Compat HFusion to HIVM Mapping -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Compat/HFusion/DeviceMapping.h"
#include "bishengir/Conversion/ToHIVM/Utils.h"

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HFusion/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Interfaces/ExtraBufferOpInterface.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"

#include <optional>
#include <string>
#include <type_traits>

#define DEBUG_TYPE "compat-hfusion-to-hivm"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using namespace mlir;
using namespace mlir::hivm;
using namespace bishengir::to_hivm;

namespace {

void copyAttrIfPresent(Operation *srcOp, Operation *dstOp, StringRef attrName) {
  if (Attribute attr = srcOp->getAttr(attrName)) {
    if (!dstOp->getAttr(attrName))
      dstOp->setAttr(attrName, attr);
  }
}

bool isInsideHostFunc(Operation *op) {
  auto parentFunc = op->getParentOfType<func::FuncOp>();
  return parentFunc && hacc::utils::isHost(parentFunc);
}

bool hasLegacyHFusionMarkAttr(Operation *op) {
  return op->hasAttr(hfusion::MultiBufferAttr::name) ||
         op->hasAttr(hfusion::StrideAlignDimsAttr::name) ||
         op->hasAttr(hfusion::StrideAlignValueInByteAttr::name);
}

hivm::CompareMode mapCompareModeHFusionToHiVM(hfusion::CompareFn hsCmpMode) {
  switch (hsCmpMode) {
  case hfusion::CompareFn::veq:
    return hivm::CompareMode::EQ;
  case hfusion::CompareFn::vne:
    return hivm::CompareMode::NE;
  case hfusion::CompareFn::vle:
    return hivm::CompareMode::LE;
  case hfusion::CompareFn::vlt:
    return hivm::CompareMode::LT;
  case hfusion::CompareFn::vge:
    return hivm::CompareMode::GE;
  case hfusion::CompareFn::vgt:
    return hivm::CompareMode::GT;
  case hfusion::CompareFn::vule:
    return hivm::CompareMode::LE;
  case hfusion::CompareFn::vuge:
    return hivm::CompareMode::GE;
  case hfusion::CompareFn::vugt:
    return hivm::CompareMode::GT;
  case hfusion::CompareFn::vult:
    return hivm::CompareMode::LT;
  }
  llvm::report_fatal_error(
      "mapCompareModeHFusionToHiVM: unsupported hfusion::CompareFn");
}

bool isSignedCompareMode(hfusion::CompareFn hsCmpMode) {
  switch (hsCmpMode) {
  case hfusion::CompareFn::vule:
  case hfusion::CompareFn::vuge:
  case hfusion::CompareFn::vugt:
  case hfusion::CompareFn::vult:
    return false;
  default:
    return true;
  }
}

hivm::RoundMode mapRoundModeHFusionToHiVM(hfusion::RoundMode hsRndMode) {
  switch (hsRndMode) {
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
  case hfusion::RoundMode::HYBRID:
    return hivm::RoundMode::HYBRID;
#endif
  case hfusion::RoundMode::RINT:
    return hivm::RoundMode::RINT;
  case hfusion::RoundMode::ROUND:
    return hivm::RoundMode::ROUND;
  case hfusion::RoundMode::CEIL:
    return hivm::RoundMode::CEIL;
  case hfusion::RoundMode::FLOOR:
    return hivm::RoundMode::FLOOR;
  case hfusion::RoundMode::TRUNC:
    return hivm::RoundMode::TRUNC;
  case hfusion::RoundMode::ODD:
    return hivm::RoundMode::ODD;
  case hfusion::RoundMode::TRUNCWITHOVERFLOW:
    return hivm::RoundMode::TRUNCWITHOVERFLOW;
  }
  llvm::report_fatal_error("unsupported hfusion::RoundMode");
}

hivm::UnsignedMode
mapUnsignedModeHFusionToHiVM(hfusion::UnsignedMode hsUniMode) {
  switch (hsUniMode) {
  case hfusion::UnsignedMode::SI2SI:
    return hivm::UnsignedMode::SI2SI;
  case hfusion::UnsignedMode::SI2UI:
    return hivm::UnsignedMode::SI2UI;
  case hfusion::UnsignedMode::UI2SI:
    return hivm::UnsignedMode::UI2SI;
  case hfusion::UnsignedMode::UI2UI:
    return hivm::UnsignedMode::UI2UI;
  }
  llvm::report_fatal_error("unsupported hfusion::UnsignedMode");
}

hivm::TypeFn mapCastHFusionToHiVM(hfusion::TypeFn casting) {
  switch (casting) {
  case hfusion::TypeFn::cast_signed:
    return hivm::TypeFn::cast_signed;
  case hfusion::TypeFn::cast_unsigned:
    return hivm::TypeFn::cast_unsigned;
  case hfusion::TypeFn::bitcast:
    return hivm::TypeFn::bitcast;
  }
  llvm::report_fatal_error("unsupported hfusion::TypeFn");
}

std::optional<hivm::AtomicKind>
mapAtomicKindHFusionToHiVM(hfusion::AtomicKind hsAtKind, bool registerBased) {
  switch (hsAtKind) {
  case hfusion::AtomicKind::NONE:
    return hivm::AtomicKind::NONE;
  case hfusion::AtomicKind::ADD:
    return hivm::AtomicKind::ADD;
  case hfusion::AtomicKind::MAX:
    return hivm::AtomicKind::MAX;
  case hfusion::AtomicKind::MIN:
    return hivm::AtomicKind::MIN;
  case hfusion::AtomicKind::AND:
    return hivm::AtomicKind::AND;
  case hfusion::AtomicKind::OR:
    return hivm::AtomicKind::OR;
  case hfusion::AtomicKind::XOR:
    return hivm::AtomicKind::XOR;
  case hfusion::AtomicKind::UMAX:
    return registerBased ? hivm::AtomicKind::MAX : hivm::AtomicKind::UMAX;
  case hfusion::AtomicKind::UMIN:
    return registerBased ? hivm::AtomicKind::MIN : hivm::AtomicKind::UMIN;
  case hfusion::AtomicKind::CAS:
    if (registerBased)
      return hivm::AtomicKind::CAS;
    return std::nullopt;
  case hfusion::AtomicKind::XCHG:
    if (registerBased)
      return hivm::AtomicKind::XCHG;
    return std::nullopt;
  }
  return std::nullopt;
}

//===----------------------------------------------------------------------===//
// Legacy HFusion typed numeric attributes on standard Linalg ops
//===----------------------------------------------------------------------===//

/// Translate legacy `cast` / `hfusion.cast` attributes carrying
/// `#hfusion.type_fn<...>` on standard Linalg ops into `linalg::TypeFnAttr` so
/// the standard ToHIVM patterns can lower or explicitly reject them within the
/// same partial conversion transaction. Legacy `#hfusion.type_fn<bitcast>`
/// fails explicitly.
template <typename LinalgOpTy>
struct CompatLegacyLinalgCastAttrPattern : public OpRewritePattern<LinalgOpTy> {
  explicit CompatLegacyLinalgCastAttrPattern(MLIRContext *ctx)
      : OpRewritePattern<LinalgOpTy>(ctx, PatternBenefit(100)) {}

  LogicalResult matchAndRewrite(LinalgOpTy op,
                                PatternRewriter &rewriter) const override {
    StringRef attrName = "hfusion.cast";
    auto castAttr = op->template getAttrOfType<hfusion::TypeFnAttr>(attrName);
    if (!castAttr) {
      attrName = "cast";
      castAttr = op->template getAttrOfType<hfusion::TypeFnAttr>(attrName);
    }
    if (!castAttr)
      return failure();

    linalg::TypeFn mapped;
    switch (castAttr.getValue()) {
    case hfusion::TypeFn::cast_signed:
      mapped = linalg::TypeFn::cast_signed;
      break;
    case hfusion::TypeFn::cast_unsigned:
      mapped = linalg::TypeFn::cast_unsigned;
      break;
    case hfusion::TypeFn::bitcast:
      return rewriter.notifyMatchFailure(
          op, "legacy hfusion.type_fn<bitcast> is not supported on standard "
              "Linalg ops");
    }

    rewriter.modifyOpInPlace(op, [&]() {
      if (attrName != "cast")
        op->removeAttr(attrName);
      op->setAttr("cast",
                  linalg::TypeFnAttr::get(rewriter.getContext(), mapped));
    });
    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusion elementwise ops
//===----------------------------------------------------------------------===//

class HFusionElemwiseOpConvertor {
public:
  HFusionElemwiseOpConvertor(PatternRewriter &rewriter, Operation *op,
                             bool registerBased)
      : rewriter(rewriter), op(op), registerBased(registerBased) {
    assert(hfusion::reshape_utils::isMarkedAsElementwiseOp(op) &&
           "HFusionElemwiseOpConvertor only converts elemwise op");
  }

  template <typename OpTy> Operation *create() {
    auto dpsOp = cast<DestinationStyleOpInterface>(op);
    Location loc = dpsOp->getLoc();
    auto resultTypes = dpsOp->getResultTypes();
    auto inputs = dpsOp.getDpsInputs();
    auto inits = dpsOp.getDpsInits();

    if (registerBased) {
      bool isSigned = true;
      if (auto binOp = dyn_cast<hfusion::ElemwiseBinaryOp>(op)) {
        if (binOp.getFun() == hfusion::BinaryFn::shrui)
          isSigned = false;
      }

      if constexpr (std::is_base_of_v<
                        hivm::detail::ExtraBufferOpInterfaceTrait<OpTy>,
                        OpTy>) {
        if constexpr (std::is_same_v<OpTy, VDivOp>) {
          return rewriter.create<OpTy>(loc, resultTypes, inputs, inits,
                                       /*temp_buffer=*/Value(), isSigned);
        } else if constexpr (std::is_same_v<OpTy, VMaxOp> ||
                             std::is_same_v<OpTy, VMinOp>) {
          return rewriter.create<OpTy>(loc, resultTypes, inputs, inits,
                                       isSigned);
        } else if constexpr (std::is_same_v<OpTy, VShROp>) {
          return rewriter.create<OpTy>(loc, resultTypes, inputs, inits,
                                       /*temp_buffer=*/Value(), isSigned);
        } else {
          return rewriter.create<OpTy>(loc, resultTypes, inputs, inits,
                                       /*temp_buffer=*/Value());
        }
      } else {
        if constexpr (std::is_same_v<OpTy, VDivOp> ||
                      std::is_same_v<OpTy, VMaxOp> ||
                      std::is_same_v<OpTy, VMinOp>) {
          return rewriter.create<OpTy>(loc, resultTypes, inputs, inits,
                                       isSigned);
        } else {
          return rewriter.create<OpTy>(loc, resultTypes, inputs, inits);
        }
      }
    }

    if constexpr (std::is_same_v<OpTy, VShROp>) {
      bool isSigned = true;
      if (auto binOp = dyn_cast<hfusion::ElemwiseBinaryOp>(op))
        isSigned = binOp.getFun() != hfusion::BinaryFn::shrui;
      auto hivmOp = rewriter.create<OpTy>(loc, resultTypes, inputs, inits,
                                          /*temp_buffer=*/Value(), isSigned);
      hivmOp->setAttr("round", rewriter.getBoolAttr(false));
      return hivmOp;
    } else if constexpr (std::is_base_of_v<
                             hivm::detail::ExtraBufferOpInterfaceTrait<OpTy>,
                             OpTy>) {
      return rewriter.create<OpTy>(loc, resultTypes, inputs, inits,
                                   /*temp_buffer=*/Value());
    } else {
      return rewriter.create<OpTy>(loc, resultTypes, inputs, inits);
    }
  }

  PatternRewriter &getRewriter() { return rewriter; }
  Operation *getOp() { return op; }
  bool isRegisterBased() const { return registerBased; }

private:
  PatternRewriter &rewriter;
  Operation *op;
  bool registerBased;
};

template <> Operation *HFusionElemwiseOpConvertor::create<hivm::VCmpOp>() {
  auto dpsOp = cast<DestinationStyleOpInterface>(op);
  hfusion::CompareFn hsCmpMode = cast<hfusion::CompareOp>(op).getCompareFn();
  hivm::CompareMode hvCmpMode = mapCompareModeHFusionToHiVM(hsCmpMode);

  if (registerBased) {
    return rewriter.create<hivm::VCmpOp>(
        dpsOp->getLoc(), dpsOp->getResultTypes(), dpsOp.getDpsInputs(),
        dpsOp.getDpsInits(), isSignedCompareMode(hsCmpMode), hvCmpMode);
  }
  return rewriter.create<hivm::VCmpOp>(dpsOp->getLoc(), dpsOp->getResultTypes(),
                                       dpsOp.getDpsInputs(),
                                       dpsOp.getDpsInits(), hvCmpMode);
}

template <> Operation *HFusionElemwiseOpConvertor::create<hivm::VCastOp>() {
  auto dpsOp = cast<DestinationStyleOpInterface>(op);
  auto castOp = cast<hfusion::CastOp>(op);
  hivm::RoundMode roundMode = mapRoundModeHFusionToHiVM(castOp.getRoundMode());
  hivm::TypeFn casting = mapCastHFusionToHiVM(castOp.getCast());

  auto hivmOp = rewriter.create<hivm::VCastOp>(
      dpsOp->getLoc(), dpsOp->getResultTypes(), dpsOp.getDpsInputs(),
      dpsOp.getDpsInits(), roundMode, casting);

  if (registerBased) {
    hivm::UnsignedMode unsignedMode =
        mapUnsignedModeHFusionToHiVM(castOp.getUnsignedMode());
    hivmOp->setAttr(castOp.getEnableOverflowAttrName(),
                    rewriter.getBoolAttr(castOp.getEnableOverflow()));
    hivmOp->setAttr(castOp.getEnableSaturateAttrName(),
                    rewriter.getBoolAttr(castOp.getEnableSaturate()));
    hivmOp->setAttr(
        hivm::UnsignedModeAttr::name,
        hivm::UnsignedModeAttr::get(rewriter.getContext(), unsignedMode));
  }

  return hivmOp;
}

Operation *convertUnaryHFusionOp(HFusionElemwiseOpConvertor &b,
                                 hfusion::UnaryFn kind) {
  Operation *hivmOp = nullptr;
  switch (kind) {
  case hfusion::UnaryFn::relu:
    hivmOp = b.create<hivm::VReluOp>();
    break;
  case hfusion::UnaryFn::sqrt:
    hivmOp = b.create<hivm::VSqrtOp>();
    break;
  case hfusion::UnaryFn::rsqrt:
    hivmOp = b.create<hivm::VRsqrtOp>();
    break;
  case hfusion::UnaryFn::rec:
    hivmOp = b.create<hivm::VRecOp>();
    break;
  case hfusion::UnaryFn::vnot:
    hivmOp = b.create<hivm::VNotOp>();
    break;
  case hfusion::UnaryFn::tanh:
    hivmOp = b.create<hivm::VTanhOp>();
    break;
  case hfusion::UnaryFn::sin:
    hivmOp = b.create<hivm::VSinOp>();
    break;
  case hfusion::UnaryFn::cos:
    hivmOp = b.create<hivm::VCosOp>();
    break;
  case hfusion::UnaryFn::absi:
    hivmOp = b.create<hivm::VAbsOp>();
    break;
  case hfusion::UnaryFn::erf:
    hivmOp = b.create<hivm::VErfOp>();
    break;
  default:
    return nullptr;
  }
  copyAttrIfPresent(b.getOp(), hivmOp, "cast");
  return hivmOp;
}

Operation *convertBinaryHFusionOp(HFusionElemwiseOpConvertor &b,
                                  hfusion::BinaryFn kind) {
  Operation *hivmOp = nullptr;
  switch (kind) {
  case hfusion::BinaryFn::vor:
    hivmOp = b.create<hivm::VOrOp>();
    break;
  case hfusion::BinaryFn::vand:
    hivmOp = b.create<hivm::VAndOp>();
    break;
  case hfusion::BinaryFn::minf:
    hivmOp = b.create<hivm::VMinOp>();
    break;
  case hfusion::BinaryFn::maxf:
    hivmOp = b.create<hivm::VMaxOp>();
    break;
  case hfusion::BinaryFn::powi:
    hivmOp = b.create<hivm::VPowOp>();
    break;
  case hfusion::BinaryFn::shli:
    hivmOp = b.create<hivm::VShLOp>();
    break;
  case hfusion::BinaryFn::shrsi:
  case hfusion::BinaryFn::shrui:
    hivmOp = b.create<hivm::VShROp>();
    break;
  case hfusion::BinaryFn::divfhp: {
    auto dpsOp = cast<DestinationStyleOpInterface>(b.getOp());
    hivmOp = b.getRewriter().create<hivm::VDivOp>(
        dpsOp->getLoc(), dpsOp->getResultTypes(), dpsOp.getDpsInputs(),
        dpsOp.getDpsInits(), /*isSigned=*/true, /*isHP=*/true);
    break;
  }
  case hfusion::BinaryFn::modui:
    hivmOp = b.create<hivm::VModUIOp>();
    break;
  case hfusion::BinaryFn::mod:
    hivmOp = b.create<hivm::VModOp>();
    break;
  case hfusion::BinaryFn::vxor:
    hivmOp = b.create<hivm::VXorOp>();
    break;
  default:
    return nullptr;
  }
  copyAttrIfPresent(b.getOp(), hivmOp, "cast");
  return hivmOp;
}

template <typename SrcOp>
class HFusionElemwiseOpConverter : public OpRewritePattern<SrcOp> {
public:
  HFusionElemwiseOpConverter(MLIRContext *ctx, bool registerBased)
      : OpRewritePattern<SrcOp>(ctx), registerBased(registerBased) {}

  LogicalResult matchAndRewrite(SrcOp op,
                                PatternRewriter &rewriter) const final {
    HFusionElemwiseOpConvertor builder(rewriter, op, registerBased);
    Operation *hivmOp = nullptr;

    if constexpr (std::is_same_v<SrcOp, hfusion::ElemwiseUnaryOp>) {
      hivmOp = convertUnaryHFusionOp(builder, op.getFun());
    } else if constexpr (std::is_same_v<SrcOp, hfusion::ElemwiseBinaryOp>) {
      hivmOp = convertBinaryHFusionOp(builder, op.getFun());
    } else if constexpr (std::is_same_v<SrcOp, hfusion::CastOp>) {
      hivmOp = builder.create<hivm::VCastOp>();
    } else if constexpr (std::is_same_v<SrcOp, hfusion::CompareOp>) {
      hivmOp = builder.create<hivm::VCmpOp>();
    } else if constexpr (std::is_same_v<SrcOp, hfusion::SelectOp>) {
      hivmOp = builder.create<hivm::VSelOp>();
    }

    if (!hivmOp) {
      return rewriter.notifyMatchFailure(
          op, "unsupported hfusion elementwise operation kind");
    }

    convertInvalidScalarOperands(hivmOp, rewriter, registerBased);
    rewriter.replaceOp(op, hivmOp->getResults());
    return success();
  }

private:
  const bool registerBased;
};

class ExtractScalarForBinaryShiftOp
    : public OpRewritePattern<hfusion::ElemwiseBinaryOp> {
public:
  explicit ExtractScalarForBinaryShiftOp(MLIRContext *context,
                                         PatternBenefit benefit = 100)
      : OpRewritePattern<hfusion::ElemwiseBinaryOp>(context, benefit) {}

  LogicalResult matchAndRewrite(hfusion::ElemwiseBinaryOp binOp,
                                PatternRewriter &rewriter) const final {
    hfusion::BinaryFn kind = binOp.getFun();
    DenseSet<hfusion::BinaryFn> supported = {hfusion::BinaryFn::shli,
                                             hfusion::BinaryFn::shrsi,
                                             hfusion::BinaryFn::shrui};
    if (!supported.contains(kind))
      return failure();

    Value rhs = binOp.getInputs()[1];
    if (rhs.getType().isIntOrIndexOrFloat())
      return failure();
    if (!utils::isScalarLike(rhs))
      return failure();

    std::optional<Value> scalarMaybe =
        utils::extractScalarValue(rewriter, binOp->getLoc(), rhs);
    if (!scalarMaybe.has_value())
      return failure();

    Value scalar = *scalarMaybe;
    auto *rhsOperand = binOp.getDpsInputOperand(1);
    rewriter.modifyOpInPlace(binOp, [&]() { rhsOperand->assign(scalar); });
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Legacy HFusion data-movement, vector, atomic, and conv ops
//===----------------------------------------------------------------------===//

struct HFusionToHIVMArangeOp : public OpRewritePattern<hfusion::ArangeOp> {
  using OpRewritePattern<hfusion::ArangeOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ArangeOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureBufferSemantics() && !op.hasPureTensorSemantics()) {
      return op.emitOpError(
          "hfusion::ArangeOp should have pure buffer or tensor Semantics!");
    }
    auto resultTypeRange = op.hasPureBufferSemantics()
                               ? TypeRange()
                               : TypeRange(op->getResultTypes());
    rewriter.replaceOpWithNewOp<hivm::VArangeOp>(
        op, resultTypeRange, op.getInit(), op.getOffset(), op.getStrides());
    return success();
  }
};

struct HFusionToHIVMGatherOp : public OpRewritePattern<hfusion::GatherOp> {
  HFusionToHIVMGatherOp(MLIRContext *ctx, bool registerBased)
      : OpRewritePattern<hfusion::GatherOp>(ctx), registerBased(registerBased) {
  }

  LogicalResult matchAndRewrite(hfusion::GatherOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureBufferSemantics() && !op.hasPureTensorSemantics()) {
      return op.emitOpError(
          "hfusion::GatherOp should have pure buffer or tensor Semantics!");
    }

    if (!registerBased) {
      const auto rank = op.getSrc().getType().getRank();
      if (rank - 1 != static_cast<int64_t>(op.getAxis())) {
        return op.emitOpError(
            "can only lower hfusion.gather to hivm gather if axis is last dim");
      }
    }

    auto resultTypeRange = op.hasPureBufferSemantics()
                               ? TypeRange()
                               : TypeRange(op->getResultTypes());

    if (registerBased) {
      const auto axis = static_cast<int64_t>(op.getAxis());
      auto newOp = rewriter.create<hivm::VGatherOp>(
          op.getLoc(), resultTypeRange, op.getSrc(), op.getIndex(),
          op.getInit(), axis);
      newOp->setAttr(VFModeAttr::name,
                     VFModeAttr::get(op->getContext(), VFMode::SIMT));
      rewriter.replaceOp(op, newOp);
    } else {
      rewriter.replaceOpWithNewOp<hivm::VGatherOp>(
          op, resultTypeRange, op.getSrc(), op.getIndex(), op.getInit());
    }
    return success();
  }

private:
  const bool registerBased;
};

struct HFusionToHIVMGatherMaskOp
    : public OpRewritePattern<hfusion::GatherMaskOp> {
  using OpRewritePattern<hfusion::GatherMaskOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::GatherMaskOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureBufferSemantics() && !op.hasPureTensorSemantics()) {
      return op.emitOpError(
          "hfusion::GatherMaskOp should have pure buffer or tensor Semantics!");
    }

    auto resultTypeRange = op.hasPureBufferSemantics()
                               ? TypeRange()
                               : TypeRange(op->getResultTypes());
    ValueRange dstOperands = op.getInit();
    rewriter.replaceOpWithNewOp<hivm::VGatherMaskOp>(
        op, resultTypeRange, op.getSrc(), op.getMask(), dstOperands);
    return success();
  }
};

struct HFusionLoadOpToHIVMLoadOp : public OpRewritePattern<hfusion::LoadOp> {
  using OpRewritePattern<hfusion::LoadOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::LoadOp op,
                                PatternRewriter &rewriter) const override {
    Value src = *op.getInputs().begin();
    Value dst = *op.getOutputs().begin();
    auto res = op.getResultTensors();
    rewriter.replaceOpWithNewOp<hivm::LoadOp>(op, TypeRange(res), src, dst);
    return success();
  }
};

struct HFusionStoreOpToHIVMStoreOp : public OpRewritePattern<hfusion::StoreOp> {
  HFusionStoreOpToHIVMStoreOp(MLIRContext *ctx, bool registerBased)
      : OpRewritePattern<hfusion::StoreOp>(ctx), registerBased(registerBased) {}

  LogicalResult matchAndRewrite(hfusion::StoreOp op,
                                PatternRewriter &rewriter) const override {
    Value src = *op.getInputs().begin();
    Value dst = *op.getOutputs().begin();
    auto res = op.getResultTensors();

    std::optional<hivm::AtomicKind> hvAtomicKind =
        mapAtomicKindHFusionToHiVM(op.getAtomicKind(), registerBased);
    if (!hvAtomicKind) {
      return rewriter.notifyMatchFailure(
          op, "unsupported hfusion.store atomic kind on selected target");
    }
    auto newStoreOp =
        rewriter.create<hivm::StoreOp>(op.getLoc(), TypeRange(res), src, dst);
    newStoreOp.setAtomicKind(*hvAtomicKind);
    if (Attribute alreadySync = op->getAttr("already_sync"))
      newStoreOp->setAttr("already_sync", alreadySync);

    rewriter.replaceOp(op, newStoreOp);
    return success();
  }

private:
  const bool registerBased;
};

struct HFusionToHIVMBitcastOp : public OpRewritePattern<hfusion::BitcastOp> {
  using OpRewritePattern<hfusion::BitcastOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::BitcastOp op,
                                PatternRewriter &rewriter) const override {
    Value src = op.getInputs().front();
    Type dstType = op.getOutputs().front().getType();

    if (!op.hasPureTensorSemantics()) {
      return op->emitOpError(
          "hfusion.bitcast must be in Pure Tensor Semantics\n");
    }

    if (!hfusion::reshape_utils::isContainerAllocator(
            op.getOutputs().front().getDefiningOp())) {
      LDBG("precision loss warning: hfusion.bitcast outs() must be a container "
           "allocator (empty tensor)");
    }

    auto hivmOp = rewriter.create<hivm::BitcastOp>(op->getLoc(), dstType, src);
    rewriter.replaceOp(op, hivmOp);
    return success();
  }
};

struct HFusionPrintOpToHIVMDebugOp : public OpRewritePattern<hfusion::PrintOp> {
  using OpRewritePattern<hfusion::PrintOp>::OpRewritePattern;

  static constexpr llvm::StringLiteral HIVMDebugTypePrint = "print";

  LogicalResult matchAndRewrite(hfusion::PrintOp op,
                                PatternRewriter &rewriter) const override {
    rewriter.setInsertionPoint(op);
    Value opArg = op.getArg();
    auto isSignedAttr = op->getAttrOfType<DenseI32ArrayAttr>("is_signed");
    auto debugOp = rewriter.replaceOpWithNewOp<hivm::DebugOp>(
        op, HIVMDebugTypePrint, op.getPrefix(), op.getHex(), opArg);
    if (isSignedAttr)
      debugOp->setAttr("is_signed", isSignedAttr);
    return success();
  }
};

struct HFusionAssertOpToHIVMDebugOp
    : public OpRewritePattern<hfusion::AssertOp> {
  using OpRewritePattern<hfusion::AssertOp>::OpRewritePattern;

  static constexpr llvm::StringLiteral HIVMDebugTypeAssert = "assert";

  LogicalResult matchAndRewrite(hfusion::AssertOp op,
                                PatternRewriter &rewriter) const override {
    rewriter.setInsertionPoint(op);
    (void)rewriter.replaceOpWithNewOp<hivm::DebugOp>(
        op, HIVMDebugTypeAssert, op.getMsg(), /*hex=*/false, op.getCond());
    return success();
  }
};

struct HFusionToHIVMBarrierOp : public OpRewritePattern<hfusion::BarrierOp> {
  using OpRewritePattern<hfusion::BarrierOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::BarrierOp op,
                                PatternRewriter &rewriter) const override {
    auto pipeAll = hivm::PipeAttr::get(op.getContext(), hivm::PIPE::PIPE_ALL);
    rewriter.replaceOpWithNewOp<hivm::PipeBarrierOp>(op, pipeAll);
    return success();
  }
};

struct HFusionToHIVMMulExtOp : public OpRewritePattern<hfusion::MulExtOp> {
  HFusionToHIVMMulExtOp(MLIRContext *ctx, bool registerBased)
      : OpRewritePattern<hfusion::MulExtOp>(ctx), registerBased(registerBased) {
  }

  LogicalResult matchAndRewrite(hfusion::MulExtOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> dsts;
    if (failed(
            tensor::getOrCreateDestinations(rewriter, op.getLoc(), op, dsts)))
      return failure();
    auto hivmMulExtOp = rewriter.create<hivm::VMulExtOp>(
        op->getLoc(), op->getResultTypes(),
        ValueRange{op.getLhs(), op.getRhs()}, ValueRange{dsts});
    convertInvalidScalarOperands(hivmMulExtOp, rewriter, registerBased);
    rewriter.replaceOp(op, hivmMulExtOp);
    return success();
  }

private:
  const bool registerBased;
};

struct HFusionToHIVMMulExtUiOp : public OpRewritePattern<hfusion::MulExtUiOp> {
  HFusionToHIVMMulExtUiOp(MLIRContext *ctx, bool registerBased)
      : OpRewritePattern<hfusion::MulExtUiOp>(ctx),
        registerBased(registerBased) {}

  LogicalResult matchAndRewrite(hfusion::MulExtUiOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> dsts;
    if (failed(
            tensor::getOrCreateDestinations(rewriter, op.getLoc(), op, dsts)))
      return failure();
    auto hivmMulExtUiOp = rewriter.create<hivm::VMulExtUiOp>(
        op->getLoc(), op->getResultTypes(),
        ValueRange{op.getLhs(), op.getRhs()}, ValueRange{dsts});
    convertInvalidScalarOperands(hivmMulExtUiOp, rewriter, registerBased);
    rewriter.replaceOp(op, hivmMulExtUiOp);
    return success();
  }

private:
  const bool registerBased;
};

struct HFusionToHIVMInterleaveOp
    : public OpRewritePattern<hfusion::InterleaveOp> {
  using OpRewritePattern<hfusion::InterleaveOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::InterleaveOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> dsts;
    if (failed(
            tensor::getOrCreateDestinations(rewriter, op.getLoc(), op, dsts)))
      return failure();
    auto hivmInterleaveOp = rewriter.create<hivm::VInterleaveOp>(
        op->getLoc(), op->getResultTypes(), ValueRange(op.getInput()), dsts[0],
        hfusion::InterleaveOp::getInterLeaveChannelNums());
    rewriter.replaceOp(op, hivmInterleaveOp);
    return success();
  }
};

struct HFusionToHIVMDeinterleaveOp
    : public OpRewritePattern<hfusion::DeinterleaveOp> {
  using OpRewritePattern<hfusion::DeinterleaveOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::DeinterleaveOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> dsts;
    if (failed(
            tensor::getOrCreateDestinations(rewriter, op.getLoc(), op, dsts)))
      return failure();
    auto maybeMode =
        hivm::symbolizeDeinterleaveMode(op.getDeInterLeaveChannelIdx());
    if (!maybeMode)
      return rewriter.notifyMatchFailure(op, "invalid deinterleave channel");
    auto hivmDeinterleaveOp = rewriter.create<hivm::VDeinterleaveOp>(
        op->getLoc(), op->getResultTypes(), op.getInput(), ValueRange{dsts},
        hfusion::DeinterleaveOp::getDeInterLeaveChannelNum(), *maybeMode);
    rewriter.replaceOp(op, hivmDeinterleaveOp);
    return success();
  }
};

struct HFusionToHIVMFlipOp : public OpRewritePattern<hfusion::FlipOp> {
  using OpRewritePattern<hfusion::FlipOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::FlipOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> dsts;
    if (failed(
            tensor::getOrCreateDestinations(rewriter, op.getLoc(), op, dsts)))
      return failure();
    auto hivmFlipOp = rewriter.create<hivm::VFlipOp>(
        op->getLoc(), op->getResultTypes(), op.getInput(), dsts[0],
        op.getFlipAxis());
    rewriter.replaceOp(op, hivmFlipOp);
    return success();
  }
};

bool mayUseSimtCumsumTemplate(hfusion::CumsumOp op) {
  auto srcType = cast<ShapedType>(op.getInput().getType());
  auto cumDims = op.getCumDims();
  if (cumDims.size() != 1)
    return false;
  for (auto [dim, size] : llvm::enumerate(srcType.getShape())) {
    if (static_cast<int64_t>(dim) != cumDims[0] && size != 1)
      return false;
  }
  return true;
}

template <typename HFusionOp, typename HIVMOp>
struct HFusionToHIVMCumOp : public OpRewritePattern<HFusionOp> {
  HFusionToHIVMCumOp(MLIRContext *ctx, bool registerBased)
      : OpRewritePattern<HFusionOp>(ctx), registerBased(registerBased) {}

  LogicalResult matchAndRewrite(HFusionOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> dsts;
    if (failed(
            tensor::getOrCreateDestinations(rewriter, op.getLoc(), op, dsts)))
      return failure();

    if (registerBased) {
      auto newOp = rewriter.create<HIVMOp>(op.getLoc(), op->getResultTypes(),
                                           op.getInput(), dsts[0],
                                           op.getCumDims(), op.getReverse());
      if constexpr (std::is_same_v<HFusionOp, hfusion::CumsumOp>) {
        if (mayUseSimtCumsumTemplate(op)) {
          newOp->setAttr(VFModeAttr::name,
                         VFModeAttr::get(op->getContext(), VFMode::SIMT));
        }
      }
      if constexpr (std::is_same_v<HFusionOp, hfusion::CummaxOp> ||
                    std::is_same_v<HFusionOp, hfusion::CumminOp>) {
        newOp.setPropagateNan(op.getPropagateNan());
      }
      if (op->hasAttr("needs_compensation"))
        newOp->setAttr("needs_compensation", rewriter.getUnitAttr());
      rewriter.replaceOp(op, newOp->getResults());
    } else {
      rewriter.replaceOpWithNewOp<HIVMOp>(op, op->getResultTypes(),
                                          op.getInput(), dsts[0],
                                          op.getCumDims(), op.getReverse());
    }
    return success();
  }

private:
  const bool registerBased;
};

struct HFusionToHIVMAtomicRMWOp
    : public OpRewritePattern<hfusion::AtomicRMWOp> {
  HFusionToHIVMAtomicRMWOp(MLIRContext *ctx, bool registerBased)
      : OpRewritePattern<hfusion::AtomicRMWOp>(ctx),
        registerBased(registerBased) {}

  LogicalResult matchAndRewrite(hfusion::AtomicRMWOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> dsts;
    if (failed(
            tensor::getOrCreateDestinations(rewriter, op.getLoc(), op, dsts)))
      return failure();
    std::optional<hivm::AtomicKind> hvAtomicKind =
        mapAtomicKindHFusionToHiVM(op.getAtomicKind(), registerBased);
    if (!hvAtomicKind) {
      return rewriter.notifyMatchFailure(
          op, "unsupported hfusion.atomic_rmw atomic kind on selected target");
    }
    auto hivmAtomicOp = rewriter.create<hivm::AtomicRMWOp>(
        op->getLoc(), op->getResultTypes(), op.getInput(), op.getDst(),
        *hvAtomicKind);
    if (Attribute alreadySync = op->getAttr("already_sync"))
      hivmAtomicOp->setAttr("already_sync", alreadySync);
    rewriter.replaceOp(op, hivmAtomicOp);
    return success();
  }

private:
  const bool registerBased;
};

struct HFusionToHIVMAtomicCasOp
    : public OpRewritePattern<hfusion::AtomicCasOp> {
  using OpRewritePattern<hfusion::AtomicCasOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::AtomicCasOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> dsts;
    if (failed(
            tensor::getOrCreateDestinations(rewriter, op.getLoc(), op, dsts)))
      return failure();
    auto hivmAtomicOp = rewriter.create<hivm::AtomicCasOp>(
        op->getLoc(), op->getResultTypes(), op.getInput(), op.getDst());
    rewriter.replaceOp(op, hivmAtomicOp);
    return success();
  }
};

struct HFusionToHIVMAtomicXchgOp
    : public OpRewritePattern<hfusion::AtomicXchgOp> {
  using OpRewritePattern<hfusion::AtomicXchgOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::AtomicXchgOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> dsts;
    if (failed(
            tensor::getOrCreateDestinations(rewriter, op.getLoc(), op, dsts)))
      return failure();
    auto hivmAtomicOp = rewriter.create<hivm::AtomicXchgOp>(
        op->getLoc(), op->getResultTypes(), op.getInput(), op.getDst(),
        op.getMask());
    rewriter.replaceOp(op, hivmAtomicOp);
    return success();
  }
};

struct HFusionToHIVMConv1DOp : public OpRewritePattern<hfusion::Conv1DOp> {
  using OpRewritePattern<hfusion::Conv1DOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::Conv1DOp op,
                                PatternRewriter &rewriter) const override {
    IntegerType int1Type = rewriter.getIntegerType(1);
#ifndef BSPUB_DAVINCI_BISHENGIR_A5
    Value initCondition =
        rewriter.create<arith::ConstantIntOp>(op->getLoc(), 1, int1Type);
#else
    Value initCondition =
        rewriter.create<arith::ConstantIntOp>(op->getLoc(), int1Type, 1);
#endif
    rewriter.replaceOpWithNewOp<hivm::Conv1DL1Op>(
        op, op->getResults().front().getType(), op.getInput(), op.getWeight(),
        op.getBias(), op.getInit(), initCondition, ValueRange{}, op.getStride(),
        op.getPadding(), op.getDilation(), op.getGroups());
    return success();
  }
};

struct HFusionToHIVMConv2DOp : public OpRewritePattern<hfusion::Conv2DOp> {
  using OpRewritePattern<hfusion::Conv2DOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::Conv2DOp op,
                                PatternRewriter &rewriter) const override {
    IntegerType int1Type = rewriter.getIntegerType(1);
#ifndef BSPUB_DAVINCI_BISHENGIR_A5
    Value initCondition =
        rewriter.create<arith::ConstantIntOp>(op->getLoc(), 1, int1Type);
#else
    Value initCondition =
        rewriter.create<arith::ConstantIntOp>(op->getLoc(), int1Type, 1);
#endif
    rewriter.replaceOpWithNewOp<hivm::Conv2DL1Op>(
        op, op->getResults().front().getType(), op.getInput(), op.getWeight(),
        op.getBias(), op.getInit(), initCondition, ValueRange{},
        op.getStrideAttr(), op.getPaddingAttr(), op.getDilationAttr(),
        op.getGroups());
    return success();
  }
};

struct HFusionToHIVMConv3DOp : public OpRewritePattern<hfusion::Conv3DOp> {
  using OpRewritePattern<hfusion::Conv3DOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::Conv3DOp op,
                                PatternRewriter &rewriter) const override {
    IntegerType int1Type = rewriter.getIntegerType(1);
#ifndef BSPUB_DAVINCI_BISHENGIR_A5
    Value initCondition =
        rewriter.create<arith::ConstantIntOp>(op->getLoc(), 1, int1Type);
#else
    Value initCondition =
        rewriter.create<arith::ConstantIntOp>(op->getLoc(), int1Type, 1);
#endif
    rewriter.replaceOpWithNewOp<hivm::Conv3DL1Op>(
        op, op->getResults().front().getType(), op.getInput(), op.getWeight(),
        op.getBias(), op.getInit(), initCondition, ValueRange{},
        op.getStrideAttr(), op.getPaddingAttr(), op.getDilationAttr(),
        op.getGroups());
    return success();
  }
};

struct HFusionToHIVMSortOp : public OpRewritePattern<hfusion::SortOp> {
  using OpRewritePattern<hfusion::SortOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::SortOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> dsts;
    if (failed(
            tensor::getOrCreateDestinations(rewriter, op.getLoc(), op, dsts)))
      return failure();
    rewriter.replaceOpWithNewOp<hivm::VSortOp>(
        op, op->getResultTypes(), op.getSrc(), ValueRange{dsts},
        op.getDescending(), op.getSortAxis());
    return success();
  }
};

struct HFusionToHIVMGatherLoadOp
    : public OpRewritePattern<hfusion::GatherLoadOp> {
  using OpRewritePattern<hfusion::GatherLoadOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::GatherLoadOp op,
                                PatternRewriter &rewriter) const override {
    auto newOp = rewriter.create<hivm::GatherLoadOp>(
        op->getLoc(), op->getResultTypes(), op->getOperands());
    if (auto evict = op.getEvictAttr()) {
      auto attrVal = static_cast<hivm::EvictionPolicy>(evict.getPolicy());
      newOp->setAttr("evict",
                     hivm::EvictionPolicyAttr::get(op->getContext(), attrVal));
    }
    if (auto cache = op.getCacheAttr()) {
      auto attrVal = static_cast<hivm::CacheModifier>(cache.getPolicy());
      newOp->setAttr("cache",
                     hivm::CacheModifierAttr::get(op->getContext(), attrVal));
    }
    if (auto isVolatile = op.getIsVolatileAttr())
      newOp->setAttr("isVolatile", isVolatile);
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

struct HFusionToHIVMScatterStoreOp
    : public OpRewritePattern<hfusion::ScatterStoreOp> {
  using OpRewritePattern<hfusion::ScatterStoreOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ScatterStoreOp op,
                                PatternRewriter &rewriter) const override {
    auto newOp = rewriter.create<hivm::ScatterStoreOp>(
        op->getLoc(), op->getResultTypes(), op->getOperands());
    if (auto evict = op.getEvictAttr()) {
      auto attrVal = static_cast<hivm::EvictionPolicy>(evict.getPolicy());
      newOp->setAttr("evict",
                     hivm::EvictionPolicyAttr::get(op->getContext(), attrVal));
    }
    if (auto cache = op.getCacheAttr()) {
      auto attrVal = static_cast<hivm::CacheModifier>(cache.getPolicy());
      newOp->setAttr("cache",
                     hivm::CacheModifierAttr::get(op->getContext(), attrVal));
    }
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Legacy HFusion attribute rewrites (annotation.mark / scf.for)
//===----------------------------------------------------------------------===//

struct HFusionAttrsLowering : public OpRewritePattern<annotation::MarkOp> {
  using OpRewritePattern<annotation::MarkOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(annotation::MarkOp op,
                                PatternRewriter &rewriter) const override {
    if (isInsideHostFunc(op) || !hasLegacyHFusionMarkAttr(op))
      return failure();

    auto hfusionMultiBufferAttr = hfusion::MultiBufferAttr::name;
    auto hfusionStrideAlignDimsAttr = hfusion::StrideAlignDimsAttr::name;
    auto hfusionStrideAlignValueInByteAttr =
        hfusion::StrideAlignValueInByteAttr::name;

    rewriter.modifyOpInPlace(op, [&]() {
      if (Attribute attrVal = op->getAttr(hfusionMultiBufferAttr)) {
        op->removeAttr(hfusionMultiBufferAttr);
        op->setAttr(hivm::MultiBufferAttr::name, attrVal);
      }
      if (Attribute attrVal = op->getAttr(hfusionStrideAlignDimsAttr)) {
        op->removeAttr(hfusionStrideAlignDimsAttr);
        op->setAttr(hivm::StrideAlignDimsAttr::name, attrVal);
      }
      if (Attribute attrVal = op->getAttr(hfusionStrideAlignValueInByteAttr)) {
        op->removeAttr(hfusionStrideAlignValueInByteAttr);
        op->setAttr(hivm::StrideAlignValueInByteAttr::name, attrVal);
      }
    });
    return success();
  }
};

struct HFusionBindSubBlockAttrLowering : public OpRewritePattern<scf::ForOp> {
  using OpRewritePattern<scf::ForOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp forOp,
                                PatternRewriter &rewriter) const override {
    if (isInsideHostFunc(forOp) ||
        !forOp->hasAttrOfType<UnitAttr>(hfusion::BindSubBlockAttr::name)) {
      return failure();
    }

    auto parentFunc = forOp->getParentOfType<func::FuncOp>();
    auto coreRatio =
        parentFunc ? hivm::getCoreRatioAttr(parentFunc) : TCoreRatioAttr();
    if (coreRatio && coreRatio.getVector() < 2) {
      forOp->emitWarning(
          "[hfusion-bind-sub-block]: hivm.core_ratio<" +
          std::to_string(coreRatio.getCube()) + ", " +
          std::to_string(coreRatio.getVector()) +
          "> gives fewer than two vector sub-blocks per block; sub-block "
          "binding needs two, dropping the bind_sub_block hint");
      rewriter.modifyOpInPlace(
          forOp, [&]() { forOp->removeAttr(hfusion::BindSubBlockAttr::name); });
      return success();
    }

    rewriter.modifyOpInPlace(
        forOp, [&]() { forOp->removeAttr(hfusion::BindSubBlockAttr::name); });
    setSubBlockMapping(rewriter, forOp);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// RegBase-only SIMT ops
//===----------------------------------------------------------------------===//

struct HFusionToHIVMEmbeddingGatherOp
    : public OpRewritePattern<hfusion::EmbeddingGatherOp> {
  using OpRewritePattern<hfusion::EmbeddingGatherOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::EmbeddingGatherOp op,
                                PatternRewriter &rewriter) const override {
    auto gatherOp = rewriter.create<hivm::EmbeddingGatherOp>(
        op.getLoc(), op.getResult().getType(), op.getSrc(), op.getIndex(),
        op.getDst(), op.getBound(), op.getOffsets(), op.getNumels());
    gatherOp->setAttr(VFModeAttr::name,
                      VFModeAttr::get(op->getContext(), VFMode::SIMT));
    rewriter.replaceOp(op, gatherOp);
    return success();
  }
};

struct HFusionToHIVMIndirectLoadOp
    : public OpRewritePattern<hfusion::IndirectLoadOp> {
  using OpRewritePattern<hfusion::IndirectLoadOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::IndirectLoadOp op,
                                PatternRewriter &rewriter) const override {
    auto indirectLoadOp = rewriter.create<hivm::IndirectLoadOp>(
        op.getLoc(), op.getResult().getType(), op.getSrc(), op.getOffsets(),
        op.getDst(), op.getMask(), op.getOther());
    indirectLoadOp->setAttr("isVolatile",
                            rewriter.getBoolAttr(op.getIsVolatile()));
    indirectLoadOp->setAttr(VFModeAttr::name,
                            VFModeAttr::get(op->getContext(), VFMode::SIMT));
    rewriter.replaceOp(op, indirectLoadOp);
    return success();
  }
};

struct HFusionToHIVMStrideLoadOp
    : public OpRewritePattern<hfusion::StrideLoadOp> {
  using OpRewritePattern<hfusion::StrideLoadOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::StrideLoadOp op,
                                PatternRewriter &rewriter) const override {
    auto strideLoadOp = rewriter.create<hivm::StrideLoadOp>(
        op.getLoc(), op.getResult().getType(), op.getSrc(), op.getDst(),
        op.getOffset(), op.getOther(), op.getStride(), op.getNumel());
    strideLoadOp->setAttr(VFModeAttr::name,
                          VFModeAttr::get(op->getContext(), VFMode::SIMT));
    rewriter.replaceOp(op, strideLoadOp);
    return success();
  }
};

struct HFusionToHIVMStrideStoreOp
    : public OpRewritePattern<hfusion::StrideStoreOp> {
  using OpRewritePattern<hfusion::StrideStoreOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::StrideStoreOp op,
                                PatternRewriter &rewriter) const override {
    auto strideStoreOp = rewriter.create<hivm::StrideStoreOp>(
        op.getLoc(), op.getDst(), op.getSrc(), op.getOffset(), op.getStride(),
        op.getNumel());
    strideStoreOp->setAttr(VFModeAttr::name,
                           VFModeAttr::get(op->getContext(), VFMode::SIMT));
    rewriter.replaceOp(op, strideStoreOp);
    return success();
  }
};

struct HFusionToHIVMIndirectStoreOp
    : public OpRewritePattern<hfusion::IndirectStoreOp> {
  using OpRewritePattern<hfusion::IndirectStoreOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::IndirectStoreOp op,
                                PatternRewriter &rewriter) const override {
    auto indirectStoreOp = rewriter.create<hivm::IndirectStoreOp>(
        op.getLoc(), op.getDst(), op.getOffsets(), op.getSrc(), op.getMask());
    indirectStoreOp->setAttr(VFModeAttr::name,
                             VFModeAttr::get(op->getContext(), VFMode::SIMT));
    rewriter.replaceOp(op, indirectStoreOp);
    return success();
  }
};

struct HFusionToHIVMGatherTOp : public OpRewritePattern<hfusion::GatherTOp> {
  using OpRewritePattern<hfusion::GatherTOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::GatherTOp op,
                                PatternRewriter &rewriter) const override {
    auto gatherTOp = rewriter.create<hivm::GatherTOp>(
        op.getLoc(), op.getResult().getType(), op.getSrc(), op.getIndex(),
        op.getDst(), op.getBound(), op.getDim(), op.getSrcStride(),
        op.getIndexShape(), op.getOffsets());
    gatherTOp->setAttr(VFModeAttr::name,
                       VFModeAttr::get(op->getContext(), VFMode::SIMT));
    rewriter.replaceOp(op, gatherTOp);
    return success();
  }
};

struct HFusionToHIVMIndexPutOp : public OpRewritePattern<hfusion::IndexPutOp> {
  using OpRewritePattern<hfusion::IndexPutOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::IndexPutOp op,
                                PatternRewriter &rewriter) const override {
    auto indexPutOp = rewriter.create<hivm::IndexPutOp>(
        op.getLoc(), op.getDst(), op.getIndex(), op.getValue(),
        op.getScatterDim(), op.getBound(), op.getEndOffset(),
        op.getStartOffset(), op.getDstStride());
    indexPutOp->setAttr(VFModeAttr::name,
                        VFModeAttr::get(op->getContext(), VFMode::SIMT));
    rewriter.replaceOp(op, indexPutOp);
    return success();
  }
};

struct HFusionToHIVMScatterTOp : public OpRewritePattern<hfusion::ScatterTOp> {
  using OpRewritePattern<hfusion::ScatterTOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ScatterTOp op,
                                PatternRewriter &rewriter) const override {
    auto scatterTOp = rewriter.create<hivm::ScatterTOp>(
        op.getLoc(), op.getDst(), op.getValue(), op.getIndexTile(),
        op.getIndexBoundary(), op.getDim(), op.getDstStride(),
        op.getIndexShape(), op.getOffsets());
    scatterTOp->setAttr(VFModeAttr::name,
                        VFModeAttr::get(op->getContext(), VFMode::SIMT));
    rewriter.replaceOp(op, scatterTOp);
    return success();
  }
};

} // namespace

void bishengir::compat::populateHFusionToHIVM(RewritePatternSet &patterns,
                                              ConversionTarget &target,
                                              DeviceMappingOptions options) {
  MLIRContext *context = patterns.getContext();
  const bool registerBased = options.registerBased;

  // Standard Linalg legality belongs solely to populateLinalgToHIVM.
  target.addLegalDialect<hivm::HIVMDialect>();
  target.addIllegalDialect<hfusion::HFusionDialect>();
  target.addDynamicallyLegalOp<annotation::MarkOp>([](Operation *op) {
    return isInsideHostFunc(op) || !hasLegacyHFusionMarkAttr(op);
  });
  target.addDynamicallyLegalOp<scf::ForOp>([](Operation *op) {
    return isInsideHostFunc(op) ||
           !op->hasAttrOfType<UnitAttr>(hfusion::BindSubBlockAttr::name);
  });

  // Consume legacy HFusion typed numeric attributes on standard Linalg ops
  // before standard ToHIVM patterns run in the same partial conversion.
  patterns.add<CompatLegacyLinalgCastAttrPattern<linalg::ElemwiseUnaryOp>,
               CompatLegacyLinalgCastAttrPattern<linalg::ElemwiseBinaryOp>,
               CompatLegacyLinalgCastAttrPattern<linalg::MatmulOp>,
               CompatLegacyLinalgCastAttrPattern<linalg::BatchMatmulOp>,
               CompatLegacyLinalgCastAttrPattern<linalg::MatmulTransposeAOp>,
               CompatLegacyLinalgCastAttrPattern<linalg::MatmulTransposeBOp>>(
      context);

  patterns.add<ExtractScalarForBinaryShiftOp>(context);
  patterns.add<HFusionElemwiseOpConverter<hfusion::ElemwiseUnaryOp>,
               HFusionElemwiseOpConverter<hfusion::ElemwiseBinaryOp>,
               HFusionElemwiseOpConverter<hfusion::CompareOp>,
               HFusionElemwiseOpConverter<hfusion::SelectOp>,
               HFusionElemwiseOpConverter<hfusion::CastOp>,
               HFusionStoreOpToHIVMStoreOp, HFusionToHIVMGatherOp,
               HFusionToHIVMMulExtOp, HFusionToHIVMMulExtUiOp,
               HFusionToHIVMCumOp<hfusion::CumsumOp, hivm::VCumsumOp>,
               HFusionToHIVMCumOp<hfusion::CumprodOp, hivm::VCumprodOp>,
               HFusionToHIVMAtomicRMWOp>(context, registerBased);

  patterns.add<HFusionToHIVMBitcastOp, HFusionLoadOpToHIVMLoadOp,
               HFusionToHIVMArangeOp, HFusionToHIVMGatherMaskOp,
               HFusionToHIVMGatherLoadOp, HFusionPrintOpToHIVMDebugOp,
               HFusionAssertOpToHIVMDebugOp, HFusionToHIVMBarrierOp,
               HFusionToHIVMInterleaveOp, HFusionToHIVMDeinterleaveOp,
               HFusionToHIVMFlipOp, HFusionToHIVMSortOp,
               HFusionToHIVMScatterStoreOp, HFusionToHIVMAtomicCasOp,
               HFusionToHIVMAtomicXchgOp, HFusionToHIVMConv1DOp,
               HFusionToHIVMConv2DOp, HFusionToHIVMConv3DOp,
               HFusionAttrsLowering, HFusionBindSubBlockAttrLowering>(context);

  if (registerBased) {
    patterns.add<HFusionToHIVMEmbeddingGatherOp, HFusionToHIVMIndirectLoadOp,
                 HFusionToHIVMStrideLoadOp, HFusionToHIVMStrideStoreOp,
                 HFusionToHIVMIndirectStoreOp, HFusionToHIVMGatherTOp,
                 HFusionToHIVMIndexPutOp, HFusionToHIVMScatterTOp>(context);
    patterns.add<HFusionToHIVMCumOp<hfusion::CummaxOp, hivm::VCummaxOp>,
                 HFusionToHIVMCumOp<hfusion::CumminOp, hivm::VCumminOp>>(
        context, registerBased);
  }

  populateHFusionReductionPatterns(patterns, options);
  populateHFusionMatmulPatternsAndLegality(patterns, target, options);
}
