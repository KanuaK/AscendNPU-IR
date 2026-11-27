//===- OperandBindingsTest.cpp
//------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Extensions/Custom/OperandBindings.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "llvm/ADT/APInt.h"
#include "gtest/gtest.h"
#include <limits>

using namespace mlir;
using namespace bishengir::custom;

namespace {
TEST(OperandBindingsTest, IntegerBindsBothForms) {
  MLIRContext context;
  Builder builder(&context);
  auto index = builder.getI32IntegerAttr(2);
  for (auto form :
       {InplaceBindingForm::IndexOnly, InplaceBindingForm::IndexOrByteView}) {
    auto result = decodeInplaceBinding(index, form);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->outputIndex, index);
    EXPECT_FALSE(result->byteView);
  }
}

TEST(OperandBindingsTest, IndexBoundsRespectSignednessAndWidth) {
  MLIRContext context;
  Builder builder(&context);
  auto checked = [&](IntegerAttr attr, unsigned size) {
    return decodeInplaceBinding(attr, InplaceBindingForm::IndexOnly)
        ->getOutputIndex(size);
  };
  EXPECT_FALSE(InplaceBinding{}.getOutputIndex(1));
  EXPECT_FALSE(checked(builder.getI32IntegerAttr(-1), 300));
  EXPECT_FALSE(checked(builder.getI64IntegerAttr(int64_t{1} << 32), 1));
  auto wide = builder.getIntegerAttr(builder.getIntegerType(128),
                                     llvm::APInt(128, 1).shl(100));
  EXPECT_FALSE(checked(wide, 3));
  auto u8 = IntegerType::get(&context, 8, IntegerType::Unsigned);
  EXPECT_EQ(checked(builder.getIntegerAttr(u8, 200), 201), 200u);
  EXPECT_FALSE(checked(builder.getIntegerAttr(u8, 200), 200));
}

TEST(OperandBindingsTest, ExplicitViewKeepsItsOutputAndMap) {
  MLIRContext context;
  Builder builder(&context);
  auto index = builder.getI32IntegerAttr(1);
  auto map = AffineMapAttr::get(AffineMap::getMultiDimIdentityMap(2, &context));
  auto view = builder.getArrayAttr({index, map});
  auto result = decodeInplaceBinding(view, InplaceBindingForm::IndexOrByteView);
  ASSERT_TRUE(result);
  EXPECT_EQ(result->outputIndex, index);
  EXPECT_EQ(result->byteView, map);
  EXPECT_FALSE(decodeInplaceBinding(view, InplaceBindingForm::IndexOnly));
}

TEST(OperandBindingsTest, LinearizedViewPreservesPitchesAndRejectsOverflow) {
  MLIRContext context;
  auto row = getAffineDimExpr(0, &context), col = getAffineDimExpr(1, &context);
  auto view = [&](AffineExpr outer) {
    return AffineMap::get(2, 0, {outer, col}, &context);
  };
  auto offset = linearizeByteView(view(row * 2), {2, 3});
  ASSERT_TRUE(succeeded(offset));
  EXPECT_EQ(*offset, row * 6 + col);
  EXPECT_TRUE(failed(linearizeByteView(
      view(row * std::numeric_limits<int64_t>::max()), {2, 3})));
  EXPECT_TRUE(failed(linearizeByteView(view(row), {2})));
}

TEST(OperandBindingsTest, SplitCoordinatesCanRecombineIntoAStride) {
  MLIRContext context;
  auto dim = getAffineDimExpr(0, &context);
  auto split = AffineMap::get(2, 0, {dim.floorDiv(4), dim % 4}, &context);
  auto offset = linearizeByteView(split, {16, 4});
  ASSERT_TRUE(succeeded(offset));
  EXPECT_EQ(*offset, dim);
}

TEST(OperandBindingsTest, MissingAndMalformedBindingsAreRejected) {
  MLIRContext context;
  Builder builder(&context);
  auto index = builder.getI32IntegerAttr(0);
  const auto form = InplaceBindingForm::IndexOrByteView;
  EXPECT_FALSE(decodeInplaceBinding({}, form));
  EXPECT_FALSE(decodeInplaceBinding(builder.getStringAttr("0"), form));
  EXPECT_FALSE(decodeInplaceBinding(builder.getArrayAttr({index}), form));
  EXPECT_FALSE(
      decodeInplaceBinding(builder.getArrayAttr({index, index}), form));
  auto map = AffineMapAttr::get(AffineMap::getMultiDimIdentityMap(1, &context));
  EXPECT_FALSE(decodeInplaceBinding(builder.getArrayAttr({map, map}), form));
}
} // namespace
