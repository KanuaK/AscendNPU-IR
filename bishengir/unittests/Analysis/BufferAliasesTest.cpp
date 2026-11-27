//===- BufferAliasesTest.cpp
//------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Analysis/Access/BufferAliases.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "gtest/gtest.h"
#include <optional>

namespace {
using bishengir::access::BufferAliases;
using mlir::Value;

class BufferAliasesTest : public ::testing::Test {
protected:
  Value buffer() {
    return block.addArgument(mlir::MemRefType::get({4}, builder.getF32Type()),
                             builder.getUnknownLoc());
  }

  std::optional<bool> condition(Value source, Value candidate) const {
    for (auto alias : aliases.get(source))
      if (alias.value == candidate)
        return alias.conditional;
    return std::nullopt;
  }

  mlir::MLIRContext context;
  mlir::OpBuilder builder{&context};
  mlir::Block block;
  BufferAliases aliases;
};

TEST_F(BufferAliasesTest, ConditionalChoicePropagatesThroughViewsOnEitherSide) {
  Value lhs = buffer(), lhsView = buffer(), rhs = buffer(), rhsView = buffer();
  EXPECT_TRUE(aliases.get(lhs).empty());
  aliases.relate(lhs, lhsView, false);
  aliases.relate(rhs, rhsView, false);
  aliases.relate(lhsView, rhs, true);

  EXPECT_EQ(condition(lhs, lhsView), std::optional<bool>(false));
  EXPECT_EQ(condition(rhsView, rhs), std::optional<bool>(false));
  EXPECT_EQ(condition(lhs, rhsView), std::optional<bool>(true));
  EXPECT_EQ(condition(rhsView, lhs), std::optional<bool>(true));
}

TEST_F(BufferAliasesTest, RevisitingAnEdgePreservesTheConditionalRelation) {
  Value a = buffer(), b = buffer(), c = buffer();
  aliases.relate(a, b, false);
  aliases.relate(b, c, false);
  EXPECT_EQ(condition(a, c), std::optional<bool>(false));

  // A second path reaches the same two buffers through a conditional yield.
  aliases.relate(a, c, true);
  aliases.relate(c, a, false);
  EXPECT_EQ(condition(a, c), std::optional<bool>(true));
  EXPECT_EQ(condition(c, a), std::optional<bool>(true));

  Value view = buffer();
  aliases.relate(view, b, false);
  EXPECT_EQ(condition(view, c), std::optional<bool>(true));
  EXPECT_EQ(condition(c, view), std::optional<bool>(true));
}
} // namespace
