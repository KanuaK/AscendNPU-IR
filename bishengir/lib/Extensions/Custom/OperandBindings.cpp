//===- OperandBindings.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Extensions/Custom/OperandBindings.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/CheckedArithmetic.h"
#include <algorithm>
#include <limits>

using namespace mlir;

namespace bishengir::custom {
std::optional<unsigned>
InplaceBinding::getOutputIndex(unsigned numOutputs) const {
  if (!outputIndex)
    return std::nullopt;
  const llvm::APInt &value = outputIndex.getValue();
  if (!outputIndex.getType().isUnsignedInteger() && value.isNegative())
    return std::nullopt;
  auto index = value.getLimitedValue(numOutputs);
  if (index >= numOutputs)
    return std::nullopt;
  return static_cast<unsigned>(index);
}

std::optional<InplaceBinding> decodeInplaceBinding(Attribute binding,
                                                   InplaceBindingForm form) {
  if (auto index = dyn_cast_or_null<IntegerAttr>(binding))
    return InplaceBinding{index, {}};
  if (form == InplaceBindingForm::IndexOnly)
    return std::nullopt;
  auto pair = dyn_cast_or_null<ArrayAttr>(binding);
  if (!pair || pair.size() != 2)
    return std::nullopt;
  auto index = dyn_cast<IntegerAttr>(pair[0]);
  auto view = dyn_cast<AffineMapAttr>(pair[1]);
  if (!index || !view)
    return std::nullopt;
  return InplaceBinding{index, view};
}
namespace {
/// Bound coefficient growth before MLIR combines expressions in int64_t. Using
/// absolute values covers subtraction and intermediate sums that later cancel.
std::optional<int64_t> coefficientBound(AffineExpr expr) {
  if (isa<AffineDimExpr>(expr))
    return 1;
  if (auto cst = dyn_cast<AffineConstantExpr>(expr)) {
    int64_t value = cst.getValue();
    if (value == std::numeric_limits<int64_t>::min())
      return std::nullopt;
    return value < 0 ? -value : value;
  }
  auto binary = dyn_cast<AffineBinaryOpExpr>(expr);
  if (!binary)
    return std::nullopt;
  auto lhs = coefficientBound(binary.getLHS());
  auto rhs = coefficientBound(binary.getRHS());
  if (!lhs || !rhs)
    return std::nullopt;
  if (expr.getKind() == AffineExprKind::Add)
    return llvm::checkedAdd(*lhs, *rhs);
  if (expr.getKind() == AffineExprKind::Mul)
    return llvm::checkedMul(*lhs, *rhs);
  // Floor/ceil division and remainder may introduce a quotient and its
  // divisor during simplification. Account for both terms.
  auto divisor = dyn_cast<AffineConstantExpr>(binary.getRHS());
  if (!divisor || divisor.getValue() <= 0)
    return std::nullopt;
  auto scaled = llvm::checkedMul(std::max<int64_t>(1, *lhs), *rhs);
  return scaled ? llvm::checkedAdd(*scaled, *lhs) : std::nullopt;
}
} // namespace

FailureOr<AffineExpr> linearizeByteView(AffineMap coordinates,
                                        llvm::ArrayRef<int64_t> shape) {
  if (!coordinates || coordinates.getNumDims() != shape.size() ||
      coordinates.getNumResults() != shape.size() ||
      coordinates.getNumSymbols())
    return failure();
  int64_t pitch = 1, bound = 0;
  for (auto [coord, size] : llvm::zip_equal(
           llvm::reverse(coordinates.getResults()), llvm::reverse(shape))) {
    if (size <= 0)
      return failure();
    auto weight = coefficientBound(coord);
    auto nextBound =
        weight ? llvm::checkedMulAdd(*weight, pitch, bound) : std::nullopt;
    auto nextPitch = llvm::checkedMul(pitch, size);
    if (!nextBound || !nextPitch)
      return failure();
    pitch = *nextPitch;
    bound = *nextBound;
  }
  return makeCanonicalStridedLayoutExpr(shape, coordinates.getResults(),
                                        coordinates.getContext());
}
} // namespace bishengir::custom
