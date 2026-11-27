//===- StoragePlan.cpp --- Ascend NPU compiler ----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Transforms/Memory/StoragePlan.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/STLExtras.h"

#include "llvm/Support/CheckedArithmetic.h"
#include <algorithm>

namespace {
llvm::FailureOr<int64_t> getElementCount(llvm::ArrayRef<int64_t> shape) {
  if (llvm::any_of(shape, [](int64_t dim) { return dim < 0; }))
    return llvm::failure();
  if (llvm::is_contained(shape, int64_t{0}))
    return int64_t{0};
  int64_t count = 1;
  for (int64_t dim : shape) {
    auto next = llvm::checkedMul(count, dim);
    if (!next)
      return llvm::failure();
    count = *next;
  }
  return count;
}
// Physical coordinates of tiled layouts are either a logical coordinate,
// its tile number, or its position inside the tile. Their order may differ
// from the logical dimensions. The last physical tile may contain padding.
llvm::FailureOr<int64_t> getTileExtent(mlir::AffineExpr coord,
                                       llvm::ArrayRef<int64_t> shape,
                                       mlir::AffineMap layout) {
  if (auto dim = llvm::dyn_cast<mlir::AffineDimExpr>(coord))
    return shape[dim.getPosition()];
  auto split = llvm::dyn_cast<mlir::AffineBinaryOpExpr>(coord);
  if (!split)
    return llvm::failure();
  auto dim = llvm::dyn_cast<mlir::AffineDimExpr>(split.getLHS());
  auto divisor = llvm::dyn_cast<mlir::AffineConstantExpr>(split.getRHS());
  if (!dim || !divisor || divisor.getValue() <= 0)
    return llvm::failure();
  int64_t extent = shape[dim.getPosition()];
  int64_t tile = divisor.getValue();
  if (coord.getKind() == mlir::AffineExprKind::FloorDiv)
    return 1 + (extent - 1) / tile;
  if (coord.getKind() == mlir::AffineExprKind::Mod) {
    // A paired outer tile fixes the pitch even for a partial row. An
    // unpaired modulo is just one bounded physical coordinate.
    bool hasOuterTile =
        llvm::is_contained(layout.getResults(), dim.floorDiv(tile));
    return hasOuterTile ? tile : std::min(extent, tile);
  }
  return llvm::failure();
}

llvm::FailureOr<int64_t> getTiledStorageElements(mlir::MemRefType type) {
  mlir::AffineMap map = type.getLayout().getAffineMap();
  if (map.getNumSymbols())
    return llvm::failure();
  llvm::SmallVector<int64_t> physicalShape;
  for (mlir::AffineExpr coord : map.getResults()) {
    auto extent = getTileExtent(coord, type.getShape(), map);
    if (llvm::failed(extent))
      return llvm::failure();
    physicalShape.push_back(*extent);
  }
  return getElementCount(physicalShape);
}
} // namespace

llvm::FailureOr<int64_t>
bishengir::memory::getStaticStorageElements(mlir::MemRefType type) {
  if (!type.hasStaticShape())
    return llvm::failure();
  if (type.getLayout().isIdentity())
    return getElementCount(type.getShape());
  if (llvm::is_contained(type.getShape(), int64_t{0}))
    return int64_t{0};

  llvm::SmallVector<int64_t> strides;
  int64_t offset;
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
  if (llvm::failed(mlir::getStridesAndOffset(type, strides, offset)))
#else
  if (llvm::failed(type.getStridesAndOffset(strides, offset)))
#endif
    return getTiledStorageElements(type);
  if (mlir::ShapedType::isDynamic(offset))
    return llvm::failure();
  int64_t first = offset, last = offset;
  for (auto [dim, stride] : llvm::zip_equal(type.getShape(), strides)) {
    if (dim == 1)
      continue;
    if (mlir::ShapedType::isDynamic(stride))
      return llvm::failure();
    int64_t &bound = stride < 0 ? first : last;
    auto next = llvm::checkedMulAdd(dim - 1, stride, bound);
    if (!next)
      return llvm::failure();
    bound = *next;
  }
  auto end = llvm::checkedAdd(last, int64_t{1});
  if (first < 0 || !end)
    return llvm::failure();
  return *end;
}

llvm::FailureOr<int64_t>
bishengir::memory::getContiguousStorageBytes(llvm::ArrayRef<int64_t> shape,
                                             int64_t elementBits) {
  if (elementBits <= 0)
    return llvm::failure();

  auto elements = getElementCount(shape);
  if (llvm::failed(elements))
    return llvm::failure();
  int64_t numElements = *elements;

  constexpr int64_t kBitsPerByte = 8;
  const int64_t wholeBytes = elementBits / kBitsPerByte;
  const int64_t remBits = elementBits % kBitsPerByte;

  auto baseBytes = llvm::checkedMul(numElements, wholeBytes);
  if (!baseBytes)
    return llvm::failure();

  // Compute ceil(numElements * remBits / 8) without intermediate bit overflow:
  // numElements = 8 * q + r with 0 <= r < 8 and 0 <= remBits < 8, so
  // r * remBits <= 49 and q * remBits <= (INT64_MAX / 8) * 7 < INT64_MAX.
  const int64_t q = numElements / kBitsPerByte;
  const int64_t r = numElements % kBitsPerByte;
  const int64_t extraBytes =
      q * remBits + (r * remBits + (kBitsPerByte - 1)) / kBitsPerByte;

  auto totalBytes = llvm::checkedAdd(*baseBytes, extraBytes);
  if (!totalBytes)
    return llvm::failure();
  return *totalBytes;
}
