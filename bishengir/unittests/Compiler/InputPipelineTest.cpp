//===- InputPipelineTest.cpp
//------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Compiler/InputPipeline.h"
#include "bishengir/Conversion/ToHIVM/DeviceMapping.h"
#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "gtest/gtest.h"
#include <tuple>

using namespace mlir;
namespace {

TEST(CompilerInput, TiledAddAndTwoCallsToOneDebugDeclaration) {
  DialectRegistry registry;
  registry.insert<func::FuncDialect, arith::ArithDialect, gpu::GPUDialect>();
  MLIRContext context(registry);
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @triton_print_0() attributes {prefix = "x=", hex = false}
      func.func @add(%x: tensor<16xf32>, %y: tensor<16xf32>) -> tensor<16xf32> attributes {global_kernel} {
        func.call @triton_print_0() : () -> ()
        %sum = arith.addf %x, %y : tensor<16xf32>
        gpu.barrier
        func.call @triton_print_0() : () -> ()
        return %sum : tensor<16xf32>
      }
    })mlir",
                                            &context);
  ASSERT_TRUE(module);
  EXPECT_TRUE(bishengir::compiler::canImportStandardKernel(*module));
  PassManager pm(&context);
  pm.addPass(bishengir::compiler::createImportStandardKernelPass());
  pm.addPass(bishengir::createStandardToHIVMPass());
  ASSERT_TRUE(succeeded(pm.run(*module)));
  auto kernel = module->lookupSymbol<mlir::func::FuncOp>("add");
  ASSERT_TRUE(kernel);
  EXPECT_TRUE(mlir::hacc::utils::isDeviceEntry(kernel));
  EXPECT_FALSE(kernel->hasAttr("global_kernel"));
  EXPECT_FALSE(module->lookupSymbol("triton_print_0"));
  unsigned adds = 0, barriers = 0, prints = 0;
  module->walk([&](hivm::VAddOp) { ++adds; });
  module->walk([&](hivm::PipeBarrierOp) { ++barriers; });
  module->walk([&](hivm::DebugOp op) {
    ++prints;
    EXPECT_EQ(op.getDebugtype(), "print_prefix");
    EXPECT_EQ(op.getPrefix(), "x=");
    APInt count;
    ASSERT_TRUE(matchPattern(op.getArg(), m_ConstantInt(&count)));
    EXPECT_EQ(count, APInt(64, 2));
  });
  EXPECT_EQ(adds, 1u);
  EXPECT_EQ(barriers, 1u);
  EXPECT_EQ(prints, 2u);
}

TEST(CompilerInput, TritonLauncherAndKernelAgreeOnHiddenArgumentOrder) {
  DialectRegistry registry;
  registry.insert<func::FuncDialect, hacc::HACCDialect>();
  MLIRContext context(registry);
  context.getOrLoadDialect<hacc::HACCDialect>();
  for (auto [target, disabled, expected] :
       {std::tuple{"Ascend910B4", false, true},
        std::tuple{"Ascend910B4", true, false},
        std::tuple{"Ascend950PR_9579", true, false}}) {
    auto module = parseSourceString<ModuleOp>(R"mlir(
      func.func @kernel(%lock: memref<?xi8>, %ws: memref<?xi8>, %x: memref<?xf32>)
          attributes {global_kernel, SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64} {
        return
      })mlir",
                                              &context);
    ASSERT_TRUE(module);
    hacc::utils::setTargetDevice(*module,
                                 hacc::symbolizeTargetDeviceEnum(target));
    PassManager pm(&context);
    pm.addPass(bishengir::compiler::createImportStandardKernelPass(disabled));
    ASSERT_TRUE(succeeded(pm.run(*module)));
    auto entry = module->lookupSymbol<func::FuncOp>("kernel");
    unsigned base = expected ? 1 : 0;
    ASSERT_EQ(entry.getNumArguments(), 3u + base);
    if (expected) {
      EXPECT_TRUE(entry.getArgument(0).getType().isInteger(64));
      EXPECT_TRUE(hacc::utils::isKernelArg(entry, 0,
                                           hacc::KernelArgType::kFFTSBaseAddr));
    }
    EXPECT_TRUE(hacc::utils::isKernelArg(entry, base,
                                         hacc::KernelArgType::kSyncBlockLock));
    EXPECT_TRUE(hacc::utils::isKernelArg(entry, base + 1,
                                         hacc::KernelArgType::kWorkspace));
    EXPECT_TRUE(cast<MemRefType>(entry.getArgument(base + 2).getType())
                    .getElementType()
                    .isF32());
  }
}

TEST(CompilerInput, NonSplatReshapeExtentsRemainShapeMetadata) {
  DialectRegistry registry;
  registry
      .insert<func::FuncDialect, arith::ArithDialect, tensor::TensorDialect>();
  MLIRContext context(registry);
  auto module = parseSourceString<ModuleOp>(R"(
    module {
      func.func @reshape(%x: tensor<8xf32>) -> tensor<2x4xf32> attributes {global_kernel} {
        %dims = arith.constant dense<[2, 4]> : tensor<2xi64>
        %result = tensor.reshape %x(%dims) : (tensor<8xf32>, tensor<2xi64>) -> tensor<2x4xf32>
        return %result : tensor<2x4xf32>
      }
    })",
                                            &context);
  ASSERT_TRUE(module);
  EXPECT_TRUE(bishengir::compiler::canImportStandardKernel(*module));
  PassManager pm(&context);
  pm.addPass(bishengir::compiler::createImportStandardKernelPass());
  ASSERT_TRUE(succeeded(pm.run(*module)));
  module->walk([](tensor::ReshapeOp op) {
    EXPECT_TRUE(op.getShape().getDefiningOp<arith::ConstantOp>());
  });
}

TEST(CompilerInput, NestedLegacyAttributeAndOrdinaryCallSelectCompatibility) {
  DialectRegistry registry;
  registry.insert<func::FuncDialect>();
  MLIRContext context(registry);
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @external()
      func.func @kernel() attributes {global_kernel, frontend = {options = {hfusion.runtime_hint}}} {
        func.call @external() : () -> ()
        return
      }
    })mlir",
                                            &context);
  ASSERT_TRUE(module);
  auto function = module->lookupSymbol<func::FuncOp>("kernel");
  EXPECT_EQ(bishengir::findHFusionInput(*module), function.getOperation());
  function->removeAttr("frontend");
  EXPECT_FALSE(bishengir::findHFusionInput(*module));
  EXPECT_FALSE(bishengir::compiler::canImportStandardKernel(*module));
}
} // namespace
