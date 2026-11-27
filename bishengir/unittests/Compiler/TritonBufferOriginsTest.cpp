//===- TritonBufferOriginsTest.cpp
//------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Parser/Parser.h"
#include "gtest/gtest.h"

using namespace mlir;
namespace {
class TritonBufferOrigins : public testing::Test {
protected:
  TritonBufferOrigins() {
    context.loadDialect<arith::ArithDialect, cf::ControlFlowDialect,
                        func::FuncDialect, memref::MemRefDialect,
                        scf::SCFDialect>();
  }
  MLIRContext context;
};

TEST_F(TritonBufferOrigins,
       LocalAllocationDoesNotHideLoopCarriedEntryAddresses) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    func.func @kernel(%a: memref<16xi8>, %b: memref<16xi8>, %cond: i1, %n: index) -> memref<16xi8> {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %r = scf.for %i = %zero to %n step %one iter_args(%carry = %a) -> (memref<16xi8>) {
        %next = arith.select %cond, %carry, %b : memref<16xi8>
        scf.yield %next : memref<16xi8>
      }
      %local = memref.alloc() : memref<16xi8>
      %selected = arith.select %cond, %local, %r : memref<16xi8>
      return %selected : memref<16xi8>
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  auto fn = module->lookupSymbol<func::FuncOp>("kernel");
  auto ret = cast<func::ReturnOp>(fn.front().getTerminator());
  auto roots = utils::collectMemRefOrigins(ret.getOperand(0));
  ASSERT_EQ(roots.size(), 3u);
  EXPECT_TRUE(llvm::is_contained(roots, fn.getArgument(0)));
  EXPECT_TRUE(llvm::is_contained(roots, fn.getArgument(1)));
  EXPECT_TRUE(llvm::any_of(
      roots, [](Value v) { return v.getDefiningOp<memref::AllocOp>(); }));
}

TEST_F(TritonBufferOrigins,
       WhileExitAndBothEdgesOfConditionalBranchContribute) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    func.func @kernel(%a: memref<16xi8>, %b: memref<16xi8>, %c: memref<16xi8>, %cond: i1) -> memref<16xi8> {
      %r = scf.while (%next = %a) : (memref<16xi8>) -> memref<16xi8> {
        scf.condition(%cond) %next : memref<16xi8>
      } do {
      ^bb0(%current: memref<16xi8>):
        scf.yield %b : memref<16xi8>
      }
      cf.cond_br %cond, ^exit(%r : memref<16xi8>), ^exit(%c : memref<16xi8>)
    ^exit(%joined: memref<16xi8>):
      return %joined : memref<16xi8>
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  auto fn = module->lookupSymbol<func::FuncOp>("kernel");
  auto ret = cast<func::ReturnOp>(fn.getBody().back().getTerminator());
  auto roots = utils::collectMemRefOrigins(ret.getOperand(0));
  ASSERT_EQ(roots.size(), 3u);
  for (unsigned i = 0; i < 3; ++i)
    EXPECT_TRUE(llvm::is_contained(roots, fn.getArgument(i)));
}

TEST_F(TritonBufferOrigins, SwitchInsideExecuteRegionKeepsEveryExit) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    func.func @kernel(%a: memref<16xi8>, %b: memref<16xi8>, %index: index) -> memref<16xi8> {
      %result = scf.execute_region -> memref<16xi8> {
        %r = scf.index_switch %index -> memref<16xi8>
        case 1 { scf.yield %a : memref<16xi8> }
        default { scf.yield %b : memref<16xi8> }
        scf.yield %r : memref<16xi8>
      }
      return %result : memref<16xi8>
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  auto fn = module->lookupSymbol<func::FuncOp>("kernel");
  auto roots = utils::collectMemRefOrigins(
      cast<func::ReturnOp>(fn.front().getTerminator()).getOperand(0));
  ASSERT_EQ(roots.size(), 2u);
  EXPECT_TRUE(llvm::is_contained(roots, fn.getArgument(0)));
  EXPECT_TRUE(llvm::is_contained(roots, fn.getArgument(1)));
}

TEST_F(TritonBufferOrigins, OpaqueRepresentationChangeDoesNotInventAnArgument) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    func.func @kernel(%a: memref<16xi8>, %matrix: memref<4x4xi8>) -> (memref<16xi8>, memref<16xi8>) {
      %flat = builtin.unrealized_conversion_cast %matrix : memref<4x4xi8> to memref<16xi8>
      %converted:2 = builtin.unrealized_conversion_cast %a : memref<16xi8> to memref<16xi8>, memref<16xi8>
      return %converted#1, %flat : memref<16xi8>, memref<16xi8>
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  auto fn = module->lookupSymbol<func::FuncOp>("kernel");
  for (Value result :
       cast<func::ReturnOp>(fn.front().getTerminator()).getOperands()) {
    auto roots = utils::collectMemRefOrigins(result);
    ASSERT_EQ(roots.size(), 1u);
    EXPECT_EQ(roots.front(), result);
  }
}
} // namespace
