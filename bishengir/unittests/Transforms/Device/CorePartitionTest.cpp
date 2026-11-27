//===- CorePartitionTest.cpp
//------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Transforms/Device/CorePartition.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Parser/Parser.h"
#include "gtest/gtest.h"

using namespace mlir;
namespace {
TEST(CorePartition, SplitPreservesAttributesAndBody) {
  DialectRegistry registry;
  registry.insert<func::FuncDialect, hivm::HIVMDialect>();
  MLIRContext ctx(registry);
  auto module = parseSourceString<ModuleOp>(R"(
    module {
      func.func @kernel(%x: i32 {tt.divisibility = 32 : i32}) -> i32 {
        return %x : i32
      }
    })",
                                            &ctx);
  ASSERT_TRUE(module);
  auto f = module->lookupSymbol<func::FuncOp>("kernel");
  auto split = hivm::createSplitMixFunctions(f);
  ASSERT_TRUE(succeeded(split));
  EXPECT_EQ(split->first.getSymName(), "kernel_mix_aic");
  EXPECT_EQ(split->second.getSymName(), "kernel_mix_aiv");
  for (auto half : {split->first, split->second}) {
    EXPECT_TRUE(half->hasAttr(hivm::TPartOfMixAttr::name));
    EXPECT_EQ(cast<IntegerAttr>(half.getArgAttr(0, "tt.divisibility")).getInt(),
              32);
    EXPECT_EQ(cast<func::ReturnOp>(half.front().getTerminator()).getOperand(0),
              half.getArgument(0));
  }
}
TEST(CorePartition, PreexistingSplitSymbolLeavesOriginalFunctionIntact) {
  DialectRegistry registry;
  registry.insert<func::FuncDialect, hivm::HIVMDialect>();
  MLIRContext ctx(registry);
  auto module = parseSourceString<ModuleOp>(R"(
    module {
      func.func @kernel() { return }
      func.func private @kernel_mix_aiv()
    })",
                                            &ctx);
  ASSERT_TRUE(module);
  auto f = module->lookupSymbol<func::FuncOp>("kernel");
  ScopedDiagnosticHandler expected(&ctx,
                                   [](Diagnostic &) { return success(); });
  EXPECT_TRUE(failed(hivm::createSplitMixFunctions(f)));
  EXPECT_EQ(f.getSymName(), "kernel");
  EXPECT_FALSE(module->lookupSymbol("kernel_mix_aic"));
}
} // namespace
