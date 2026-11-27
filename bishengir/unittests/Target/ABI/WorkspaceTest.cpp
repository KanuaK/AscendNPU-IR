//===- WorkspaceTest.cpp - Workspace ABI unit tests -----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Target/ABI/Workspace.h"

#include "gtest/gtest.h"

#include <cstdint>
#include <limits>

using namespace bishengir::abi;

namespace {

TEST(WorkspaceABITest, OrderedAndUnorderedMultiSlotOffsets) {
  auto single = getWorkspaceAllocationEnd({200}, 3200);
  ASSERT_TRUE(llvm::succeeded(single));
  EXPECT_EQ(*single, 3400);

  auto ordered = getWorkspaceAllocationEnd({0, 100, 200, 300}, 80);
  ASSERT_TRUE(llvm::succeeded(ordered));
  EXPECT_EQ(*ordered, 380);

  auto unordered = getWorkspaceAllocationEnd({200, 0, 300, 100}, 80);
  ASSERT_TRUE(llvm::succeeded(unordered));
  EXPECT_EQ(*unordered, 380);

  auto reverseTwo = getWorkspaceAllocationEnd({100, 0}, 50);
  ASSERT_TRUE(llvm::succeeded(reverseTwo));
  EXPECT_EQ(*reverseTwo, 150);
}

TEST(WorkspaceABITest, EmptyAllocationReturnsZeroForValidOffsets) {
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  auto zeroAtOffset = getWorkspaceAllocationEnd({128, 32}, 0);
  ASSERT_TRUE(llvm::succeeded(zeroAtOffset));
  EXPECT_EQ(*zeroAtOffset, 0);

  auto zeroAtMax = getWorkspaceAllocationEnd({kMax}, 0);
  ASSERT_TRUE(llvm::succeeded(zeroAtMax));
  EXPECT_EQ(*zeroAtMax, 0);
}

TEST(WorkspaceABITest, RejectsIllegalSlotsNegativeValuesAndOverflow) {
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();

  // Empty slot list.
  EXPECT_TRUE(llvm::failed(getWorkspaceAllocationEnd({}, 64)));
  EXPECT_TRUE(llvm::failed(getWorkspaceAllocationEnd({}, 0)));

  // Negative allocation size or negative offset (even for empty allocation).
  EXPECT_TRUE(llvm::failed(getWorkspaceAllocationEnd({0}, -1)));
  EXPECT_TRUE(llvm::failed(getWorkspaceAllocationEnd({-16}, 32)));
  EXPECT_TRUE(llvm::failed(getWorkspaceAllocationEnd({128, -1}, 32)));
  EXPECT_TRUE(llvm::failed(getWorkspaceAllocationEnd({128, -1}, 0)));

  // Exact INT64_MAX boundary succeeds; +1 overflows and fails.
  auto exactMax = getWorkspaceAllocationEnd({0, kMax - 10}, 10);
  ASSERT_TRUE(llvm::succeeded(exactMax));
  EXPECT_EQ(*exactMax, kMax);

  EXPECT_TRUE(llvm::failed(getWorkspaceAllocationEnd({0, kMax - 10}, 11)));
  EXPECT_TRUE(llvm::failed(getWorkspaceAllocationEnd({kMax}, 1)));
}

} // namespace
