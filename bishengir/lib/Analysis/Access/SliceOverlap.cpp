//===- SliceOverlap.cpp --- Ascend NPU compiler ---------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Analysis/Access/SliceOverlap.h"

#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "llvm/Support/CheckedArithmetic.h"
#include <cstddef>

bool bishengir::access::areProvablyDisjoint(
    const mlir::HyperrectangularSlice &lhs,
    const mlir::HyperrectangularSlice &rhs) {
  auto lhsOffsets = lhs.getMixedOffsets();
  auto lhsSizes = lhs.getMixedSizes();
  auto lhsStrides = lhs.getMixedStrides();
  auto rhsOffsets = rhs.getMixedOffsets();
  auto rhsSizes = rhs.getMixedSizes();
  auto rhsStrides = rhs.getMixedStrides();

  const size_t rank = lhsOffsets.size();
  if (lhsSizes.size() != rank || lhsStrides.size() != rank ||
      rhsOffsets.size() != rank || rhsSizes.size() != rank ||
      rhsStrides.size() != rank) {
    return false;
  }

  bool hasEmptyDim = false;
  for (size_t i = 0; i < rank; ++i) {
    auto lhsSize = mlir::getConstantIntValue(lhsSizes[i]);
    auto rhsSize = mlir::getConstantIntValue(rhsSizes[i]);
    if ((lhsSize && *lhsSize < 0) || (rhsSize && *rhsSize < 0))
      return false;
    if ((lhsSize && *lhsSize == 0) || (rhsSize && *rhsSize == 0))
      hasEmptyDim = true;
  }
  if (hasEmptyDim)
    return true;

  for (size_t i = 0; i < rank; ++i) {
    auto lhsOffset = mlir::getConstantIntValue(lhsOffsets[i]);
    auto lhsSize = mlir::getConstantIntValue(lhsSizes[i]);
    auto lhsStride = mlir::getConstantIntValue(lhsStrides[i]);
    auto rhsOffset = mlir::getConstantIntValue(rhsOffsets[i]);
    auto rhsSize = mlir::getConstantIntValue(rhsSizes[i]);
    auto rhsStride = mlir::getConstantIntValue(rhsStrides[i]);
    if (!lhsOffset || !lhsSize || !lhsStride || !rhsOffset || !rhsSize ||
        !rhsStride || *lhsStride <= 0 || *rhsStride <= 0) {
      continue;
    }

    auto lhsLast = llvm::checkedMulAdd(*lhsSize - 1, *lhsStride, *lhsOffset);
    auto rhsLast = llvm::checkedMulAdd(*rhsSize - 1, *rhsStride, *rhsOffset);
    if (!lhsLast || !rhsLast)
      continue;

    if (*lhsLast < *rhsOffset || *rhsLast < *lhsOffset)
      return true;
  }

  return false;
}
