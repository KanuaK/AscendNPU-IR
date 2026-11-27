//===- NumericCastUtils.cpp - Unified MLIR/HIVM numeric cast utils --------===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HIVM/Utils/NumericCastUtils.h"
#include "bishengir/Transforms/regbase/Normalize/Utils/CastingTemplateHelpers.h"
#include "llvm/ADT/APSInt.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"

using namespace mlir;
using namespace mlir::hivm;

NumericCastAttrInterface::~NumericCastAttrInterface() = default;

NumericCastSemantics mlir::hivm::extractNumericCastSemantics(hivm::VCastOp op) {
  NumericCastSemantics semantics;
  semantics.roundMode = op.getRoundMode();
  semantics.castFn = op.getCast();
  if (auto mode = op->getAttrOfType<hivm::UnsignedModeAttr>(
          hivm::UnsignedModeAttr::name)) {
    semantics.unsignedMode = mode.getValue();
  } else if (auto mode = op->getAttrOfType<hivm::UnsignedModeAttr>(
                 kCastUnsignedModeAttrName)) {
    semantics.unsignedMode = mode.getValue();
  }
  if (auto saturate =
          op->getAttrOfType<BoolAttr>(kCastEnableSaturateAttrName)) {
    semantics.enableSaturate = saturate.getValue();
  }
  if (auto overflow =
          op->getAttrOfType<BoolAttr>(kCastEnableOverflowAttrName)) {
    semantics.enableOverflow = overflow.getValue();
  }
  auto overflowMode = getOverflowModeAnnotation(op);
  semantics.enableSaturate |= hasSaturateOverflowModeAnnotation(op);
  if (!op->hasAttr(kCastEnableOverflowAttrName))
    semantics.enableOverflow =
        getCastAnnotationBool(op, kEnableOverflowAttr)
            .value_or(overflowMode && *overflowMode == "trunc");
  if (hasSaturateOverflowModeAnnotation(op)) {
    bool srcUnsigned =
        getCastAnnotationBool(op, kSaturateSrcUnsignedAttr).value_or(false);
    bool dstUnsigned =
        getCastAnnotationBool(op, kSaturateDstUnsignedAttr).value_or(false);
    semantics.unsignedMode =
        srcUnsigned ? (dstUnsigned ? UnsignedMode::UI2UI : UnsignedMode::UI2SI)
                    : (dstUnsigned ? UnsignedMode::SI2UI : UnsignedMode::SI2SI);
  }
  return semantics;
}

namespace {
static FailureOr<Value> roundToIntegral(OpBuilder &b, Location loc,
                                        Value source, RoundMode mode) {
  switch (mode) {
  case RoundMode::RINT:
    return b.create<math::RoundEvenOp>(loc, source).getResult();
  case RoundMode::ROUND:
    return b.create<math::RoundOp>(loc, source).getResult();
  case RoundMode::FLOOR:
    return b.create<math::FloorOp>(loc, source).getResult();
  case RoundMode::CEIL:
    return b.create<math::CeilOp>(loc, source).getResult();
  case RoundMode::TRUNC:
    return b.create<math::TruncOp>(loc, source).getResult();
  default:
    return failure();
  }
}

// Compare in the source representation. Widening the compile-time bounds by
// one bit also represents UINT64_MAX and a negative signed lower bound.
static Value clampInteger(OpBuilder &b, Location loc, Value x, bool unsignedSrc,
                          const APInt &lower, const APInt &upper) {
  unsigned width = cast<IntegerType>(x.getType()).getWidth();
  unsigned boundWidth = lower.getBitWidth();
  APInt min = unsignedSrc ? APInt(boundWidth, 0)
                          : APInt::getSignedMinValue(width).sext(boundWidth);
  APInt max = unsignedSrc ? APInt::getMaxValue(width).zext(boundWidth)
                          : APInt::getSignedMaxValue(width).sext(boundWidth);
  auto constant = [&](const APInt &bits) {
    return b.create<arith::ConstantOp>(
        loc, b.getIntegerAttr(x.getType(), bits.trunc(width)));
  };
  if (lower.sgt(min))
    x = unsignedSrc
            ? b.create<arith::MaxUIOp>(loc, x, constant(lower)).getResult()
            : b.create<arith::MaxSIOp>(loc, x, constant(lower)).getResult();
  if (upper.slt(max))
    x = unsignedSrc
            ? b.create<arith::MinUIOp>(loc, x, constant(upper)).getResult()
            : b.create<arith::MinSIOp>(loc, x, constant(upper)).getResult();
  return x;
}

static Value integerCast(OpBuilder &b, Location loc, Value x, IntegerType dst,
                         bool unsignedSrc, bool unsignedDst, bool saturate) {
  auto src = cast<IntegerType>(x.getType());
  unsigned sw = src.getWidth(), dw = dst.getWidth();
  if (saturate) {
    unsigned wide = std::max(sw, dw) + 1;
    auto lower =
        unsignedDst ? APInt(wide, 0) : APInt::getSignedMinValue(dw).sext(wide);
    auto upper = unsignedDst ? APInt::getMaxValue(dw).zext(wide)
                             : APInt::getSignedMaxValue(dw).sext(wide);
    x = clampInteger(b, loc, x, unsignedSrc, lower, upper);
  }
  if (sw == dw)
    return x;
  if (sw > dw)
    return b.create<arith::TruncIOp>(loc, dst, x);
  return unsignedSrc ? b.create<arith::ExtUIOp>(loc, dst, x).getResult()
                     : b.create<arith::ExtSIOp>(loc, dst, x).getResult();
}

static FailureOr<Value> toBool(OpBuilder &b, Location loc, Value x) {
  Type src = x.getType();
  if (src.isInteger(1))
    return x;
  if (isa<FloatType>(src)) {
    // IEEE -0 is false and every NaN is true. Use integer bits because
    // device floating-point ordered compares can discard NaNs.
    if (!src.isF16() && !src.isBF16() && !src.isF32() && !src.isF64())
      return failure();
    unsigned width = src.getIntOrFloatBitWidth();
    auto integer = b.getIntegerType(width);
    x = b.create<arith::BitcastOp>(loc, integer, x);
    Value magnitude = b.create<arith::ConstantOp>(
        loc, b.getIntegerAttr(integer, APInt::getSignedMaxValue(width)));
    x = b.create<arith::AndIOp>(loc, x, magnitude);
  }
  Value zero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(x.getType()));
  return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, x, zero)
      .getResult();
}

static std::optional<arith::RoundingMode> toArithRound(RoundMode mode) {
  switch (mode) {
  case RoundMode::RINT:
    return arith::RoundingMode::to_nearest_even;
  case RoundMode::ROUND:
    return arith::RoundingMode::to_nearest_away;
  case RoundMode::FLOOR:
    return arith::RoundingMode::downward;
  case RoundMode::CEIL:
    return arith::RoundingMode::upward;
  case RoundMode::TRUNC:
    return arith::RoundingMode::toward_zero;
  default:
    return std::nullopt;
  }
}
} // namespace

FailureOr<Value>
mlir::hivm::emitNumericScalarCast(OpBuilder &b, Location loc, Value x, Type dst,
                                  const NumericCastSemantics &s) {
  Type src = x.getType();
  if (!src.isIntOrFloat() || !dst.isIntOrFloat())
    return failure();
  if (s.castFn == TypeFn::bitcast) {
    if (src == dst)
      return x;
    if (src.getIntOrFloatBitWidth() != dst.getIntOrFloatBitWidth())
      return failure();
    return b.create<arith::BitcastOp>(loc, dst, x).getResult();
  }
  if (dst.isInteger(1))
    return toBool(b, loc, x);
  const bool unsignedCast = s.castFn == TypeFn::cast_unsigned;
  bool unsignedSrc = unsignedCast || src.isInteger(1);
  bool unsignedDst = unsignedCast;
  if (s.unsignedMode != UnsignedMode::SI2SI) {
    unsignedSrc = s.unsignedMode == UnsignedMode::UI2UI ||
                  s.unsignedMode == UnsignedMode::UI2SI || src.isInteger(1);
    unsignedDst = s.unsignedMode == UnsignedMode::UI2UI ||
                  s.unsignedMode == UnsignedMode::SI2UI;
  }
  if (auto integer = dyn_cast<IntegerType>(src)) {
    if (auto dstInt = dyn_cast<IntegerType>(dst))
      return integerCast(b, loc, x, dstInt, unsignedSrc, unsignedDst,
                         s.enableSaturate);
    auto floatTy = cast<FloatType>(dst);
    if (src.isInteger(1)) {
      Value one = b.create<arith::ConstantOp>(loc, b.getFloatAttr(dst, 1.0));
      Value zero = b.create<arith::ConstantOp>(loc, b.getFloatAttr(dst, 0.0));
      return b.create<arith::SelectOp>(loc, x, one, zero).getResult();
    }
    if (s.enableSaturate) {
      llvm::APSInt bound(integer.getWidth() + 1, /*isUnsigned=*/true);
      bool exact;
      auto status = APFloat::getLargest(floatTy.getFloatSemantics())
                        .convertToInteger(bound, APFloat::rmTowardZero, &exact);
      if (!(status & APFloat::opInvalidOp) && !bound.isNegative() &&
          !bound.isSignBitSet())
        x = clampInteger(b, loc, x, unsignedSrc,
                         -static_cast<const APInt &>(bound), bound);
    }
    if (s.roundMode == RoundMode::RINT ||
        integer.getWidth() <=
            APFloat::semanticsPrecision(floatTy.getFloatSemantics()))
      return unsignedSrc ? b.create<arith::UIToFPOp>(loc, dst, x).getResult()
                         : b.create<arith::SIToFPOp>(loc, dst, x).getResult();
  }
  if (src == dst)
    return roundToIntegral(b, loc, x, s.roundMode);
  if (isa<FloatType>(src) && isa<FloatType>(dst)) {
    auto sw = src.getIntOrFloatBitWidth(), dw = dst.getIntOrFloatBitWidth();
    if (sw < dw)
      return b.create<arith::ExtFOp>(loc, dst, x).getResult();
    if (sw == dw)
      return failure();
    if (!s.enableSaturate) {
      if (auto mode = toArithRound(s.roundMode)) {
        auto op = b.create<arith::TruncFOp>(loc, dst, x);
        op.setRoundingmodeAttr(
            arith::RoundingModeAttr::get(b.getContext(), *mode));
        return op.getResult();
      }
    }
  }
  auto deviceCast = [&](Type dest, Value input, RoundMode mode) -> Value {
    bool useUnsigned = isa<FloatType>(src) ? unsignedDst : unsignedSrc;
    return b.create<DeviceCastOp>(
        loc, dest, input, RoundModeAttr::get(b.getContext(), mode),
        TypeFnAttr::get(b.getContext(), useUnsigned ? TypeFn::cast_unsigned
                                                    : TypeFn::cast_signed),
        b.getBoolAttr(s.enableSaturate));
  };
  if (isa<FloatType>(src) && isa<IntegerType>(dst)) {
    bool wrap =
        !s.enableSaturate &&
        (s.enableOverflow || s.roundMode == RoundMode::TRUNCWITHOVERFLOW);
    if (s.enableSaturate && dst.isInteger(8) && (src.isF32() || src.isBF16())) {
      // AVE has f32->i32 and f16->i8, but no f32->i8. The signed
      // i32 saturation interval contains both signed and unsigned i8.
      Value wide = b.create<DeviceCastOp>(
          loc, b.getI32Type(), x,
          RoundModeAttr::get(b.getContext(), s.roundMode),
          TypeFnAttr::get(b.getContext(), TypeFn::cast_signed),
          b.getBoolAttr(true));
      return integerCast(b, loc, wide, cast<IntegerType>(dst), false,
                         unsignedDst, true);
    }
    if (wrap && dst.getIntOrFloatBitWidth() < 32) {
      Value word = deviceCast(b.getI32Type(), x, RoundMode::TRUNCWITHOVERFLOW);
      return b.create<arith::TruncIOp>(loc, dst, word).getResult();
    }
    if (!s.enableSaturate && !wrap && toArithRound(s.roundMode)) {
      if (s.roundMode != RoundMode::TRUNC)
        x = *roundToIntegral(b, loc, x, s.roundMode);
      if (dst.isInteger(8) && (src.isF32() || src.isBF16())) {
        Value wide = b.create<arith::FPToSIOp>(loc, b.getI32Type(), x);
        return b.create<arith::TruncIOp>(loc, dst, wide).getResult();
      }
      return unsignedDst ? b.create<arith::FPToUIOp>(loc, dst, x).getResult()
                         : b.create<arith::FPToSIOp>(loc, dst, x).getResult();
    }
  }
  return deviceCast(dst, x, s.roundMode);
}

std::optional<hivm::RoundMode>
mlir::hivm::decodeNumericRoundModeAttr(Attribute attr) {
  if (!attr)
    return std::nullopt;
  if (auto hivmAttr = dyn_cast<hivm::RoundModeAttr>(attr))
    return hivmAttr.getValue();
  if (auto *iface =
          attr.getDialect().getRegisteredInterface<NumericCastAttrInterface>())
    return iface->decodeRoundMode(attr);
  return std::nullopt;
}

std::optional<hivm::UnsignedMode>
mlir::hivm::decodeNumericUnsignedModeAttr(Attribute attr) {
  if (!attr)
    return std::nullopt;
  if (auto hivmAttr = dyn_cast<hivm::UnsignedModeAttr>(attr))
    return hivmAttr.getValue();
  if (auto *iface =
          attr.getDialect().getRegisteredInterface<NumericCastAttrInterface>())
    return iface->decodeUnsignedMode(attr);
  return std::nullopt;
}

FailureOr<std::optional<hivm::RoundMode>>
mlir::hivm::resolveNumericRoundMode(Operation *op) {
  Attribute attr = op->getAttr(kCastRoundModeAttrName);
  if (!attr)
    attr = op->getAttr(hivm::RoundModeAttr::name);
  if (!attr) {
    if (auto roundable = dyn_cast<arith::ArithRoundingModeInterface>(op)) {
      if (auto standard = roundable.getRoundingModeAttr()) {
        switch (standard.getValue()) {
        case arith::RoundingMode::to_nearest_even:
          return std::optional(RoundMode::RINT);
        case arith::RoundingMode::to_nearest_away:
          return std::optional(RoundMode::ROUND);
        case arith::RoundingMode::downward:
          return std::optional(RoundMode::FLOOR);
        case arith::RoundingMode::upward:
          return std::optional(RoundMode::CEIL);
        case arith::RoundingMode::toward_zero:
          return std::optional(RoundMode::TRUNC);
        }
      }
    }
    return std::optional<hivm::RoundMode>(std::nullopt);
  }
  auto decoded = decodeNumericRoundModeAttr(attr);
  if (!decoded)
    return failure();
  return decoded;
}

FailureOr<std::optional<hivm::UnsignedMode>>
mlir::hivm::resolveNumericUnsignedMode(Operation *op) {
  Attribute attr = op->getAttr(kCastUnsignedModeAttrName);
  if (!attr)
    attr = op->getAttr(hivm::UnsignedModeAttr::name);
  if (!attr)
    return std::optional<hivm::UnsignedMode>(std::nullopt);
  auto decoded = decodeNumericUnsignedModeAttr(attr);
  if (!decoded)
    return failure();
  return decoded;
}

bool mlir::hivm::getNumericEnableSaturate(Operation *op) {
  auto attr = op->getAttrOfType<BoolAttr>(kCastEnableSaturateAttrName);
  return attr && attr.getValue();
}
