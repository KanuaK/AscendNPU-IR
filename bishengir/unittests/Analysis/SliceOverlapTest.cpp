//===- SliceOverlapTest.cpp - Access slice overlap unit tests -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Analysis/Access/SliceOverlap.h"

#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Interfaces/SubsetOpInterface.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "gtest/gtest.h"

#include <cstdint>
#include <limits>

using namespace bishengir::access;
using namespace mlir;

namespace {

HyperrectangularSlice makeStaticSlice(OpBuilder &b, ArrayRef<int64_t> offsets,
                                      ArrayRef<int64_t> sizes,
                                      ArrayRef<int64_t> strides) {
  SmallVector<OpFoldResult> o, s, st;
  for (int64_t v : offsets)
    o.push_back(b.getIndexAttr(v));
  for (int64_t v : sizes)
    s.push_back(b.getIndexAttr(v));
  for (int64_t v : strides)
    st.push_back(b.getIndexAttr(v));
  return HyperrectangularSlice(o, s, st);
}

TEST(SliceOverlapTest, UnitStrideAdjacentAndOverlapping) {
  MLIRContext ctx;
  OpBuilder b(&ctx);

  auto left = makeStaticSlice(b, {0}, {4}, {1});
  auto adjacent = makeStaticSlice(b, {4}, {4}, {1});
  auto overlapping = makeStaticSlice(b, {3}, {4}, {1});

  EXPECT_TRUE(areProvablyDisjoint(left, adjacent));
  EXPECT_TRUE(areProvablyDisjoint(adjacent, left));
  EXPECT_FALSE(areProvablyDisjoint(left, overlapping));
  EXPECT_FALSE(areProvablyDisjoint(overlapping, left));
}

TEST(SliceOverlapTest, PositiveStrideUsesLastActualCoordinate) {
  MLIRContext ctx;
  OpBuilder b(&ctx);

  // Accesses {0, 4} -> last coordinate is (2 - 1) * 4 + 0 = 4.
  auto lhs = makeStaticSlice(b, {0}, {2}, {4});
  // Accesses {5, 9} -> disjoint because 4 < 5, even though size * stride = 8.
  auto rhsDisjoint = makeStaticSlice(b, {5}, {2}, {4});
  // Accesses {4, 8} -> overlaps at 4.
  auto rhsTouch = makeStaticSlice(b, {4}, {2}, {4});
  // Interleaved {0, 2, 4} vs {1, 3, 5} -> bounding intervals overlap,
  // conservatively reported as not provably disjoint.
  auto even = makeStaticSlice(b, {0}, {3}, {2});
  auto odd = makeStaticSlice(b, {1}, {3}, {2});

  EXPECT_TRUE(areProvablyDisjoint(lhs, rhsDisjoint));
  EXPECT_TRUE(areProvablyDisjoint(rhsDisjoint, lhs));
  EXPECT_FALSE(areProvablyDisjoint(lhs, rhsTouch));
  EXPECT_FALSE(areProvablyDisjoint(even, odd));
}

TEST(SliceOverlapTest, NonPositiveStridesAndNegativeOffsets) {
  MLIRContext ctx;
  OpBuilder b(&ctx);

  auto zeroStride = makeStaticSlice(b, {0}, {1}, {0});
  auto negStride = makeStaticSlice(b, {0}, {2}, {-1});
  auto other = makeStaticSlice(b, {10}, {2}, {1});

  EXPECT_FALSE(areProvablyDisjoint(zeroStride, other));
  EXPECT_FALSE(areProvablyDisjoint(negStride, other));

  // Negative offsets with positive strides remain sound.
  auto negLhs = makeStaticSlice(b, {-10}, {3}, {1}); // [-10, -8]
  auto negDisjoint = makeStaticSlice(b, {-7}, {3}, {1});
  auto negOverlap = makeStaticSlice(b, {-8}, {3}, {1});
  EXPECT_TRUE(areProvablyDisjoint(negLhs, negDisjoint));
  EXPECT_FALSE(areProvablyDisjoint(negLhs, negOverlap));
}

TEST(SliceOverlapTest, EmptySliceProvesDisjointEvenWithDynamicBounds) {
  MLIRContext ctx;
  OpBuilder b(&ctx);
  Block block;
  Value dyn = block.addArgument(b.getIndexType(), b.getUnknownLoc());

  SmallVector<OpFoldResult> emptyOffsets{OpFoldResult(dyn),
                                         OpFoldResult(b.getIndexAttr(0))};
  SmallVector<OpFoldResult> emptySizes{OpFoldResult(b.getIndexAttr(0)),
                                       OpFoldResult(dyn)};
  SmallVector<OpFoldResult> dynPair{OpFoldResult(dyn), OpFoldResult(dyn)};

  HyperrectangularSlice emptyWithDyn(emptyOffsets, emptySizes, dynPair);
  HyperrectangularSlice arbitrary(dynPair, dynPair, dynPair);

  EXPECT_TRUE(areProvablyDisjoint(emptyWithDyn, arbitrary));
  EXPECT_TRUE(areProvablyDisjoint(arbitrary, emptyWithDyn));
}

TEST(SliceOverlapTest, UnknownBoundsAndMultiDimensionalProof) {
  MLIRContext ctx;
  OpBuilder b(&ctx);
  Block block;
  Value dyn = block.addArgument(b.getIndexType(), b.getUnknownLoc());

  // Dim 0 is dynamic, dim 1 is provably disjoint -> whole slices are disjoint.
  SmallVector<OpFoldResult> lhsOffsets{OpFoldResult(dyn),
                                       OpFoldResult(b.getIndexAttr(0))};
  SmallVector<OpFoldResult> rhsOffsets{OpFoldResult(dyn),
                                       OpFoldResult(b.getIndexAttr(4))};
  SmallVector<OpFoldResult> sizes{OpFoldResult(dyn),
                                  OpFoldResult(b.getIndexAttr(4))};
  SmallVector<OpFoldResult> unitStrides{OpFoldResult(b.getIndexAttr(1)),
                                        OpFoldResult(b.getIndexAttr(1))};
  HyperrectangularSlice lhs(lhsOffsets, sizes, unitStrides);
  HyperrectangularSlice rhs(rhsOffsets, sizes, unitStrides);
  EXPECT_TRUE(areProvablyDisjoint(lhs, rhs));

  // Both dims dynamic or overlapping -> conservative false.
  SmallVector<OpFoldResult> unkOffset{OpFoldResult(dyn)};
  SmallVector<OpFoldResult> zeroOffset{OpFoldResult(b.getIndexAttr(0))};
  SmallVector<OpFoldResult> size4{OpFoldResult(b.getIndexAttr(4))};
  SmallVector<OpFoldResult> stride1{OpFoldResult(b.getIndexAttr(1))};
  HyperrectangularSlice unkLhs(unkOffset, size4, stride1);
  HyperrectangularSlice unkRhs(zeroOffset, size4, stride1);
  EXPECT_FALSE(areProvablyDisjoint(unkLhs, unkRhs));
}

TEST(SliceOverlapTest, RankMismatchScalarAndOverflowConservative) {
  MLIRContext ctx;
  OpBuilder b(&ctx);

  // Rank mismatch -> conservative false.
  auto s1d = makeStaticSlice(b, {0}, {4}, {1});
  auto s2d = makeStaticSlice(b, {10, 10}, {4, 4}, {1, 1});
  EXPECT_FALSE(areProvablyDisjoint(s1d, s2d));

  // 0-D scalar slices refer to the same scalar element.
  auto scalarA = makeStaticSlice(b, {}, {}, {});
  auto scalarB = makeStaticSlice(b, {}, {}, {});
  EXPECT_FALSE(areProvablyDisjoint(scalarA, scalarB));

  // Overflow in (size - 1) * stride + offset stays conservative on that dim.
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  auto overflow1D = makeStaticSlice(b, {0}, {kMax}, {2});
  auto other1D = makeStaticSlice(b, {-10}, {2}, {1});
  EXPECT_FALSE(areProvablyDisjoint(overflow1D, other1D));

  // Size 1 does not overflow even with INT64_MAX stride: (1 - 1) * kMax + 0 =
  // 0.
  auto singleHugeStride = makeStaticSlice(b, {0}, {1}, {kMax});
  auto afterZero = makeStaticSlice(b, {1}, {2}, {1});
  EXPECT_TRUE(areProvablyDisjoint(singleHugeStride, afterZero));

  // Overflow on dim 0 still allows dim 1 to prove disjointness.
  auto overflowDim0 = makeStaticSlice(b, {0, 0}, {kMax, 2}, {2, 1});
  auto disjointDim1 = makeStaticSlice(b, {0, 2}, {2, 2}, {1, 1});
  EXPECT_TRUE(areProvablyDisjoint(overflowDim0, disjointDim1));

  // Negative static size is malformed and remains conservative.
  auto negSize = makeStaticSlice(b, {0, 0}, {-1, 0}, {1, 1});
  EXPECT_FALSE(areProvablyDisjoint(negSize, disjointDim1));
}

} // namespace
