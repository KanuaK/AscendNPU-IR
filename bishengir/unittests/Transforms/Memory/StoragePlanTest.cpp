//===- StoragePlanTest.cpp - Storage sizing and reuse unit tests ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Transforms/Memory/StoragePlan.h"
#include "bishengir/Transforms/Memory/BufferLifetimes.h"
#include "bishengir/Transforms/Memory/StorageReuse.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"

#include "llvm/ADT/SmallVector.h"
#include "gtest/gtest.h"

#include <cstdint>
#include <initializer_list>
#include <limits>
#include <utility>

using namespace bishengir::memory;
using llvm::SmallVector;

namespace {

TEST(StoragePlanTest, TiledStorageIncludesPartialPhysicalRows) {
  mlir::MLIRContext context;
  mlir::OpBuilder builder(&context);
  mlir::AffineExpr i, j;
  mlir::bindDims(&context, i, j);
  auto layout = mlir::AffineMap::get(2, 0, {i.floorDiv(4), j, i % 4}, &context);
  auto span = [&](int64_t rows, int64_t columns) {
    return getStaticStorageElements(
        mlir::MemRefType::get({rows, columns}, builder.getF32Type(), layout));
  };
  ASSERT_EQ(*span(8, 3), 24);
  ASSERT_EQ(*span(5, 3), 24);
  ASSERT_EQ(*span(2, 3), 12);
  ASSERT_EQ(*span(0, 3), 0);
  EXPECT_TRUE(llvm::failed(span(INT64_MAX, 3)));
}

TEST(StoragePlanTest, StandaloneModuloHasNoOuterTilePadding) {
  mlir::MLIRContext context;
  mlir::OpBuilder builder(&context);
  auto i = builder.getAffineDimExpr(0);
  auto layout = mlir::AffineMap::get(1, 0, i % 1048576);
  auto span = getStaticStorageElements(
      mlir::MemRefType::get({2}, builder.getF32Type(), layout));
  ASSERT_TRUE(llvm::succeeded(span));
  EXPECT_EQ(*span, 2);
}

TEST(StoragePlanTest, PhysicalSpanIncludesLayoutOffsetGapsAndReverseStrides) {
  mlir::MLIRContext context;
  mlir::OpBuilder builder(&context);
  auto span = [&](llvm::ArrayRef<int64_t> shape, int64_t offset,
                  llvm::ArrayRef<int64_t> strides) {
    auto layout = mlir::StridedLayoutAttr::get(&context, offset, strides);
    auto type = mlir::MemRefType::get(shape, builder.getF32Type(), layout);
    return getStaticStorageElements(type);
  };

  // Addresses range from 2 through 14, measured from the allocated base.
  auto padded = span({2, 3}, 6, {8, -2});
  ASSERT_TRUE(llvm::succeeded(padded));
  EXPECT_EQ(*padded, 15);
  auto singleton = span({1, 3}, 2, {mlir::ShapedType::kDynamic, 1});
  ASSERT_TRUE(llvm::succeeded(singleton));
  EXPECT_EQ(*singleton, 5);
  auto empty = span({0, 3}, 2, {8, 1});
  ASSERT_TRUE(llvm::succeeded(empty));
  EXPECT_EQ(*empty, 0);

  EXPECT_TRUE(llvm::failed(span({2, 3}, 0, {8, -2})));
  EXPECT_TRUE(llvm::failed(span({2}, 0, {mlir::ShapedType::kDynamic})));
  EXPECT_TRUE(llvm::failed(span({2}, INT64_MAX, {1})));
}

TEST(StoragePlanTest, ContiguousStorageBytesSubByteAndNormal) {
  // Scalar (empty shape).
  auto scalarI1 = getContiguousStorageBytes({}, 1);
  ASSERT_TRUE(llvm::succeeded(scalarI1));
  EXPECT_EQ(*scalarI1, 1);

  auto scalarI4 = getContiguousStorageBytes({}, 4);
  ASSERT_TRUE(llvm::succeeded(scalarI4));
  EXPECT_EQ(*scalarI4, 1);

  auto scalarF32 = getContiguousStorageBytes({}, 32);
  ASSERT_TRUE(llvm::succeeded(scalarF32));
  EXPECT_EQ(*scalarF32, 4);

  // Sub-byte i1/i4 bit packing with ceil-to-byte rounding.
  EXPECT_EQ(*getContiguousStorageBytes({7}, 1), 1);
  EXPECT_EQ(*getContiguousStorageBytes({8}, 1), 1);
  EXPECT_EQ(*getContiguousStorageBytes({9}, 1), 2);
  EXPECT_EQ(*getContiguousStorageBytes({2048}, 1), 256);
  EXPECT_EQ(*getContiguousStorageBytes({1}, 4), 1);
  EXPECT_EQ(*getContiguousStorageBytes({2}, 4), 1);
  EXPECT_EQ(*getContiguousStorageBytes({3}, 4), 2);
  EXPECT_EQ(*getContiguousStorageBytes({2, 16}, 4), 16);

  // Multi-dimensional byte-addressable shapes.
  EXPECT_EQ(*getContiguousStorageBytes({16, 16}, 16), 512);
  EXPECT_EQ(*getContiguousStorageBytes({800}, 32), 3200);

  // Zero extent produces zero bytes even alongside huge positive dims.
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  EXPECT_EQ(*getContiguousStorageBytes({0, kMax, kMax}, 32), 0);
}

TEST(StoragePlanTest, ContiguousStorageBytesRejectsInvalidAndOverflow) {
  constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();

  EXPECT_TRUE(llvm::failed(getContiguousStorageBytes({16}, 0)));
  EXPECT_TRUE(llvm::failed(getContiguousStorageBytes({16}, -8)));
  EXPECT_TRUE(llvm::failed(getContiguousStorageBytes({-1}, 8)));
  EXPECT_TRUE(llvm::failed(getContiguousStorageBytes({kMin}, 8)));
  // Zero extent must not hide an unknown/negative dimension.
  EXPECT_TRUE(llvm::failed(getContiguousStorageBytes({0, -1}, 8)));
  EXPECT_TRUE(llvm::failed(getContiguousStorageBytes({0, kMin}, 8)));

  // Exact boundary without spurious intermediate bit overflow.
  auto maxI1 = getContiguousStorageBytes({kMax}, 1);
  ASSERT_TRUE(llvm::succeeded(maxI1));
  EXPECT_EQ(*maxI1, (kMax / 8) + 1);

  auto maxI8 = getContiguousStorageBytes({kMax}, 8);
  ASSERT_TRUE(llvm::succeeded(maxI8));
  EXPECT_EQ(*maxI8, kMax);

  // True byte overflow must fail.
  EXPECT_TRUE(llvm::failed(getContiguousStorageBytes({kMax}, 9)));
  EXPECT_TRUE(llvm::failed(getContiguousStorageBytes({kMax / 2, 4}, 8)));
}

TEST(StorageReuseTest, SequentialPlacementUsesAlignedSizeAndCheckedCapacity) {
  auto result = planSequentialStorage({17, 0, 20}, 32, 64);
  ASSERT_TRUE(llvm::succeeded(result));
  EXPECT_EQ(result->offsets, (SmallVector<uint64_t>{0, 32, 32}));
  EXPECT_EQ(result->totalSize, 64u);
  EXPECT_TRUE(llvm::failed(planSequentialStorage({17, 20}, 32, 63)));
  EXPECT_TRUE(llvm::failed(planSequentialStorage({}, 0, 64)));
  EXPECT_TRUE(
      llvm::failed(planSequentialStorage({UINT64_MAX, 1}, 1, UINT64_MAX)));
}

TEST(StorageReuseTest, SectionalPlacementKeepsEachBoundsOwner) {
  auto plan = computeSectionalSplit({{0, 32}, {32, 32}}, 8, 40, true);
  ASSERT_TRUE(llvm::succeeded(plan));
  ASSERT_TRUE(plan->head.has_value());
  EXPECT_EQ(plan->head->extent, 8u);
  ASSERT_TRUE(plan->tail.has_value());
  EXPECT_EQ(plan->tail->offset, 48u);
  ASSERT_EQ(plan->entrySlices.size(), 2u);
  EXPECT_EQ(plan->entrySlices[0].extent, 24u);
  EXPECT_EQ(plan->entrySlices[1].extent, 16u);
  EXPECT_EQ(plan->entrySlices[1].sourceIndex, 1u);
  auto merged = computeSectionalSplit({{0, 32}, {32, 32}}, 8, 40, false);
  ASSERT_TRUE(llvm::succeeded(merged));
  ASSERT_EQ(merged->entrySlices.size(), 1u);
  EXPECT_EQ(merged->entrySlices.front().extent, 40u);
  EXPECT_TRUE(
      llvm::failed(computeSectionalSplit({{0, 32}, {64, 32}}, 8, 40, true)));
}

TEST(StorageReuseTest, BankResidueSatisfiesBothAlignmentAndAddressRange) {
  EXPECT_EQ(findAlignedResidueOffset({17, 4096}, 256, 2048, 256), 256u);
  EXPECT_FALSE(findAlignedResidueOffset({0, 4096}, 128, 2048, 256));
  EXPECT_FALSE(findAlignedResidueOffset({0, 256}, 256, 2048, 256));
  EXPECT_FALSE(findAlignedResidueOffset({UINT64_MAX, 1}, 0, 256, 32));
}

TEST(StorageReuseTest, IntersectionsIncludeInteriorOfMergedLifetimes) {
  BufferLifetimes group, use;
  group.append({}, 0, 2);
  group.append({}, 2, 7);
  group.append({}, 7, 9);
  use.append({}, 4, 5);
  auto overlaps = group.timeOverlaps(use);
  ASSERT_EQ(overlaps.size(), 1u);
  EXPECT_EQ(overlaps.front().first, 4);
  EXPECT_EQ(overlaps.front().second, 5);
}

TEST(StorageReuseTest, BoundaryReuseRequiresEverySimultaneousOwner) {
  mlir::MLIRContext context;
  mlir::OpBuilder builder(&context);
  mlir::Block block;
  auto fresh = [&] {
    return block.addArgument(builder.getI32Type(), builder.getUnknownLoc());
  };
  auto first = fresh(), second = fresh(), output = fresh();
  BufferLifetimes read, write;
  read.append(first, 0, 3);
  read.append(second, 1, 3);
  write.append(output, 3, 7);
  EXPECT_TRUE(read.hasReuseConflict(write, [&](mlir::Value a, mlir::Value b) {
    return a == first && b == output;
  }));
  EXPECT_FALSE(read.hasReuseConflict(write, [&](mlir::Value a, mlir::Value b) {
    return (a == first || a == second) && b == output;
  }));
}

TEST(StorageReuseTest, InteriorPointCannotAuthorizeReuseFromRetainedOwners) {
  mlir::MLIRContext context;
  mlir::OpBuilder builder(&context);
  mlir::Block block;
  auto fresh = [&] {
    return block.addArgument(builder.getI32Type(), builder.getUnknownLoc());
  };
  BufferLifetimes group, during, later;
  group.append(fresh(), 0, 8);
  group.append(fresh(), 3, 4);
  during.append(fresh(), 3, 3);
  later.append(fresh(), 9, 10);
  auto allow = [](mlir::Value, mlir::Value) { return true; };
  EXPECT_TRUE(group.hasReuseConflict(during, allow));
  EXPECT_TRUE(during.hasReuseConflict(group, allow));
  EXPECT_FALSE(group.hasReuseConflict(later, allow));
}

TEST(StorageReuseTest, AdjacentPositionsCanReachTheLastRepresentableTime) {
  BufferLifetimes group, last;
  group.append({}, INT64_MAX, INT64_MAX);
  group.append({}, INT64_MAX - 1, INT64_MAX - 1);
  group.append(group);
  last.append({}, INT64_MAX, INT64_MAX);
  EXPECT_TRUE(group.intersects(last));
  EXPECT_EQ(group.timeOverlaps(last).size(), 1u);
}

} // namespace
