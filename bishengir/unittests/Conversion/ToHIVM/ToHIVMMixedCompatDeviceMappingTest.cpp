//===- ToHIVMMixedCompatDeviceMappingTest.cpp - Mixed ToHIVM+Compat tests -===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Exercises single-transaction composition of bishengir::populateLinalgToHIVM
// and bishengir::compat::populateHFusionToHIVM.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Compat/HFusion/CompilerInterfaces.h"
#include "bishengir/Compat/HFusion/DeviceMapping.h"
#include "bishengir/Conversion/ToHIVM/DeviceMapping.h"
#include "bishengir/Dialect/HIVM/IR/BlockSyncPolicy.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Transforms/DialectConversion.h"

#include "gtest/gtest.h"

using namespace mlir;

namespace {

void registerMixedDialects(DialectRegistry &registry) {
  registry
      .insert<affine::AffineDialect, annotation::AnnotationDialect,
              arith::ArithDialect, bufferization::BufferizationDialect,
              func::FuncDialect, hacc::HACCDialect, hfusion::HFusionDialect,
              hivm::HIVMDialect, linalg::LinalgDialect, memref::MemRefDialect,
              scf::SCFDialect, scope::ScopeDialect, tensor::TensorDialect>();
}

OwningOpRef<ModuleOp> parseModule(MLIRContext &ctx, StringRef ir) {
  auto module = parseSourceString<ModuleOp>(ir, &ctx);
  EXPECT_TRUE(static_cast<bool>(module));
  if (module)
    EXPECT_TRUE(succeeded(verify(*module)));
  return module;
}

template <typename OpTy> unsigned countOps(ModuleOp module) {
  unsigned count = 0;
  module.walk([&](OpTy) { ++count; });
  return count;
}

LogicalResult runMixedMapping(ModuleOp module,
                              bishengir::DeviceMappingOptions options) {
  RewritePatternSet patterns(module.getContext());
  ConversionTarget target(*module.getContext());
  bishengir::populateLinalgToHIVM(patterns, target, options);
  bishengir::compat::populateHFusionToHIVM(patterns, target, options);
  return applyPartialConversion(module, target, std::move(patterns));
}

TEST(ToHIVMMixedCompatDeviceMappingTest,
     LegacyFusionExportsExactDeviceSyncSemantics) {
  DialectRegistry registry;
  registerMixedDialects(registry);
  bishengir::compat::registerHFusionCompilerInterfaces(registry);
  MLIRContext context(registry);
  auto module = parseModule(context, R"mlir(
    func.func @direct() attributes {hfusion.fusion_kind = #hfusion.fusion_kind<SHALLOW_CV>} { return }
    func.func @workspace() attributes {hfusion.fusion_kind = #hfusion.fusion_kind<MIX_CV>} { return }
    func.func @other() attributes {test.unrelated = #hfusion.fusion_kind<SHALLOW_CV>} { return }
  )mlir");
  ASSERT_TRUE(module);
  PassManager pm(&context);
  pm.addPass(bishengir::createMapToDevicePass({}));
  ASSERT_TRUE(succeeded(pm.run(*module)));
  for (StringRef name : {"direct", "workspace", "other"}) {
    auto fn = module->lookupSymbol<func::FuncOp>(name);
    EXPECT_EQ(fn->hasAttr(hivm::kSyncAtComputeUsers), name == "direct");
  }
}

TEST(ToHIVMMixedCompatDeviceMappingTest, RegistryOwnsLegacyInputMapping) {
  constexpr StringLiteral input = R"mlir(
    func.func @shift(%x: memref<16xi32>, %n: i32, %out: memref<16xi32>) {
      hfusion.elemwise_binary {fun = #hfusion.binary_fn<shrui>}
          ins(%x, %n : memref<16xi32>, i32) outs(%out : memref<16xi32>)
      return
    }
  )mlir";
  for (bool withCompatibility : {false, true}) {
    DialectRegistry registry;
    registerMixedDialects(registry);
    if (withCompatibility)
      bishengir::compat::registerHFusionCompilerInterfaces(registry);
    MLIRContext ctx(registry);
    auto module = parseModule(ctx, input);
    ASSERT_TRUE(module);
    PassManager pm(&ctx);
    pm.addPass(bishengir::createMapToDevicePass({}));
    EXPECT_EQ(succeeded(pm.run(*module)), withCompatibility);
    EXPECT_EQ(countOps<hivm::VShROp>(*module), withCompatibility ? 1u : 0u);
  }
}

TEST(ToHIVMMixedCompatDeviceMappingTest, SingleTransactionMixedModule) {
  DialectRegistry registry;
  registerMixedDialects(registry);
  MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();

  constexpr StringLiteral kMixedIR = R"mlir(
module {
  func.func @mixed_kernel(
      %a: tensor<16x32xf16>, %b: tensor<32x64xf16>, %c: tensor<16x64xf32>,
      %x: memref<16xi32>, %shift: i32, %out_i32: memref<16xi32>,
      %rsrc: tensor<8x16xf32>, %rinit: tensor<8xf32>) -> (tensor<16x64xf32>, tensor<8xf32>) {
    %mm = linalg.matmul ins(%a, %b : tensor<16x32xf16>, tensor<32x64xf16>)
        outs(%c : tensor<16x64xf32>) -> tensor<16x64xf32>
    hfusion.elemwise_binary {fun = #hfusion.binary_fn<shrui>}
        ins(%x, %shift : memref<16xi32>, i32) outs(%out_i32 : memref<16xi32>)
    %zero = arith.constant 0.0 : f32
    %zeros = linalg.fill ins(%zero : f32) outs(%rinit : tensor<8xf32>) -> tensor<8xf32>
    %red = linalg.reduce { arith.addf }
        ins(%rsrc : tensor<8x16xf32>) outs(%zeros : tensor<8xf32>) dimensions = [1]
    annotation.mark %mm {hfusion.multi_buffer = 2 : i32} : tensor<16x64xf32>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    scf.for %i = %c0 to %c2 step %c1 {
    } {hfusion.bind_sub_block}
    return %mm, %red : tensor<16x64xf32>, tensor<8xf32>
  }
}
)mlir";

  auto module = parseModule(ctx, kMixedIR);
  ASSERT_TRUE(module);
  bishengir::DeviceMappingOptions opts{
      bishengir::MatmulMapping::MacroInstruction, /*registerBased=*/false};
  ASSERT_TRUE(succeeded(runMixedMapping(*module, opts)));
  EXPECT_TRUE(succeeded(verify(*module)));
  EXPECT_EQ(countOps<hivm::MmadL1Op>(*module), 1u);
  EXPECT_EQ(countOps<hivm::VShROp>(*module), 1u);
  EXPECT_EQ(countOps<hivm::VReduceOp>(*module), 1u);

  module->walk([](hivm::VShROp shrOp) {
    EXPECT_FALSE(shrOp.getIsSigned());
    auto roundAttr = shrOp->getAttrOfType<BoolAttr>("round");
    ASSERT_TRUE(static_cast<bool>(roundAttr));
    EXPECT_FALSE(roundAttr.getValue());
  });
  module->walk([](annotation::MarkOp markOp) {
    EXPECT_FALSE(markOp->hasAttr(hfusion::MultiBufferAttr::name));
    EXPECT_TRUE(markOp->hasAttr(hivm::MultiBufferAttr::name));
  });
  module->walk([](scf::ForOp forOp) {
    EXPECT_FALSE(forOp->hasAttr(hfusion::BindSubBlockAttr::name));
    EXPECT_TRUE(forOp->hasAttr("map_for_to_forall"));
  });
}

TEST(ToHIVMMixedCompatDeviceMappingTest, ReduceWithIndexAcrossTargets) {
  DialectRegistry registry;
  registerMixedDialects(registry);
  MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();

  constexpr StringLiteral kIR = R"mlir(
module {
  func.func @rwi(%src: tensor<32x16xi32>, %idx: tensor<32x16xi32>)
      -> (tensor<32xi32>, tensor<32xi32>) {
    %v = tensor.empty() : tensor<32xi32>
    %i = tensor.empty() : tensor<32xi32>
    %0:2 = hfusion.reduce_with_index {already_initialize_init, tie_break_left = false, unsigned_src = true}
        <min> ins(%src, %idx : tensor<32x16xi32>, tensor<32x16xi32>)
        outs(%v, %i : tensor<32xi32>, tensor<32xi32>) dimensions = [1]
        -> tensor<32xi32>, tensor<32xi32>
    return %0#0, %0#1 : tensor<32xi32>, tensor<32xi32>
  }
}
)mlir";

  auto memMod = parseModule(ctx, kIR);
  ASSERT_TRUE(memMod);
  bishengir::DeviceMappingOptions memOpts;
  memOpts.registerBased = false;
  ASSERT_TRUE(succeeded(runMixedMapping(*memMod, memOpts)));
  EXPECT_TRUE(succeeded(verify(*memMod)));
  ASSERT_EQ(countOps<hivm::VReduceOp>(*memMod), 1u);
  memMod->walk([](hivm::VReduceOp op) {
    EXPECT_EQ(op.getArith().getReduceOp(),
              hivm::ReduceOperation::min_with_index_right);
    EXPECT_TRUE(static_cast<bool>(op.getIndices()));
    EXPECT_FALSE(op->hasAttr("already_initialize_init"));
  });

  auto regMod = parseModule(ctx, kIR);
  ASSERT_TRUE(regMod);
  bishengir::DeviceMappingOptions regOpts;
  regOpts.registerBased = true;
  ASSERT_TRUE(succeeded(runMixedMapping(*regMod, regOpts)));
  EXPECT_TRUE(succeeded(verify(*regMod)));
  ASSERT_EQ(countOps<hivm::VReduceOp>(*regMod), 1u);
  regMod->walk([](hivm::VReduceOp op) {
    EXPECT_EQ(op.getArith().getReduceOp(),
              hivm::ReduceOperation::min_with_index_right);
    EXPECT_TRUE(op.getUnsignedSrc());
    EXPECT_FALSE(op.getTieBreakLeft());
    EXPECT_TRUE(op->hasAttr("already_initialize_init"));
  });
}

TEST(ToHIVMMixedCompatDeviceMappingTest, MatMulMxRegBaseOnlyAndIsolation) {
  DialectRegistry registry;
  registerMixedDialects(registry);
  MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();

  constexpr StringLiteral kMatMulMxIR = R"mlir(
module {
  func.func @mx(%a: tensor<4x8xi8>, %b: tensor<8x16xi8>,
                %sa: tensor<4x1xi8>, %sb: tensor<16x1xi8>) -> tensor<4x16xf32> {
    %a_fp8 = arith.bitcast %a : tensor<4x8xi8> to tensor<4x8xf8E5M2>
    %b_fp8 = arith.bitcast %b : tensor<8x16xi8> to tensor<8x16xf8E5M2>
    %acc = tensor.empty() : tensor<4x16xf32>
    %res = hfusion.matmul_mx {lhsFormat = 1 : i32, rhsFormat = 1 : i32}
        ins(%a_fp8, %b_fp8, %sa, %sb :
            tensor<4x8xf8E5M2>, tensor<8x16xf8E5M2>,
            tensor<4x1xi8>, tensor<16x1xi8>)
        outs(%acc : tensor<4x16xf32>) -> tensor<4x16xf32>
    return %res : tensor<4x16xf32>
  }
}
)mlir";

  // Interleave target/pattern creation on the same thread to prove MatMulMxOp
  // legality and patterns own their options without static pollution.
  RewritePatternSet regPatterns(&ctx);
  ConversionTarget regTarget(ctx);
  bishengir::DeviceMappingOptions regOpts{bishengir::MatmulMapping::CoreOp,
                                          /*registerBased=*/true};
  bishengir::populateLinalgToHIVM(regPatterns, regTarget, regOpts);
  bishengir::compat::populateHFusionToHIVM(regPatterns, regTarget, regOpts);

  RewritePatternSet memPatterns(&ctx);
  ConversionTarget memTarget(ctx);
  bishengir::DeviceMappingOptions memOpts{bishengir::MatmulMapping::CoreOp,
                                          /*registerBased=*/false};
  bishengir::populateLinalgToHIVM(memPatterns, memTarget, memOpts);
  bishengir::compat::populateHFusionToHIVM(memPatterns, memTarget, memOpts);

  auto regMod = parseModule(ctx, kMatMulMxIR);
  ASSERT_TRUE(regMod);
  ASSERT_TRUE(succeeded(
      applyPartialConversion(*regMod, regTarget, std::move(regPatterns))));
  EXPECT_TRUE(succeeded(verify(*regMod)));
  EXPECT_EQ(countOps<hfusion::MatMulMxOp>(*regMod), 0u);
  EXPECT_EQ(countOps<hivm::MmadMxL1Op>(*regMod), 1u);

  auto memMod = parseModule(ctx, kMatMulMxIR);
  ASSERT_TRUE(memMod);
  ASSERT_TRUE(succeeded(
      applyPartialConversion(*memMod, memTarget, std::move(memPatterns))));
  EXPECT_TRUE(succeeded(verify(*memMod)));
  EXPECT_EQ(countOps<hfusion::MatMulMxOp>(*memMod), 1u);
  EXPECT_EQ(countOps<hivm::MmadMxL1Op>(*memMod), 0u);
}

TEST(ToHIVMMixedCompatDeviceMappingTest, LegacyTypedNumericAttrOnStandardOp) {
  DialectRegistry registry;
  registerMixedDialects(registry);
  MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();

  // Valid legacy cast_signed attr on standard linalg op: fails standalone,
  // consumed by compat in the same partial conversion.
  constexpr StringLiteral kLegacyCastSignedIR = R"mlir(
module {
  func.func @legacy_cast_signed(%a: tensor<8xf32>, %b: tensor<8xf32>, %out: tensor<8xf32>)
      -> tensor<8xf32> {
    %0 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>, hfusion.cast = #hfusion.type_fn<cast_signed>}
        ins(%a, %b : tensor<8xf32>, tensor<8xf32>) outs(%out : tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
)mlir";

  {
    auto standaloneMod = parseModule(ctx, kLegacyCastSignedIR);
    ASSERT_TRUE(standaloneMod);
    RewritePatternSet patterns(&ctx);
    ConversionTarget target(ctx);
    bishengir::populateLinalgToHIVM(patterns, target,
                                    bishengir::DeviceMappingOptions{});
    EXPECT_TRUE(failed(
        applyPartialConversion(*standaloneMod, target, std::move(patterns))));
  }

  {
    auto compatMod = parseModule(ctx, kLegacyCastSignedIR);
    ASSERT_TRUE(compatMod);
    ASSERT_TRUE(succeeded(
        runMixedMapping(*compatMod, bishengir::DeviceMappingOptions{})));
    EXPECT_TRUE(succeeded(verify(*compatMod)));
    EXPECT_EQ(countOps<hivm::VAddOp>(*compatMod), 1u);
  }

  // Unsupported legacy bitcast attr must fail explicitly even with compat.
  constexpr StringLiteral kLegacyBitcastIR = R"mlir(
module {
  func.func @legacy_bitcast(%a: tensor<8xi32>, %b: tensor<8xi32>, %out: tensor<8xi32>)
      -> tensor<8xi32> {
    %0 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>, hfusion.cast = #hfusion.type_fn<bitcast>}
        ins(%a, %b : tensor<8xi32>, tensor<8xi32>) outs(%out : tensor<8xi32>) -> tensor<8xi32>
    return %0 : tensor<8xi32>
  }
}
)mlir";

  auto bitcastMod = parseModule(ctx, kLegacyBitcastIR);
  ASSERT_TRUE(bitcastMod);
  EXPECT_TRUE(
      failed(runMixedMapping(*bitcastMod, bishengir::DeviceMappingOptions{})));
}

TEST(ToHIVMMixedCompatDeviceMappingTest, LegacyCastTargetAttributes) {
  DialectRegistry registry;
  registerMixedDialects(registry);
  MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();

  constexpr StringLiteral kCastIR = R"mlir(
module {
  func.func @cast_op(%src: tensor<16xf32>, %dst: tensor<16xf16>) -> tensor<16xf16> {
    %0 = hfusion.cast {round_mode = #hfusion.round_mode<rint>,
                       enable_overflow = true, enable_saturate = false,
                       unsigned_mode = #hfusion.unsigned_mode<si2si>}
        ins(%src : tensor<16xf32>) outs(%dst : tensor<16xf16>) -> tensor<16xf16>
    return %0 : tensor<16xf16>
  }
}
)mlir";

  auto regMod = parseModule(ctx, kCastIR);
  ASSERT_TRUE(regMod);
  bishengir::DeviceMappingOptions regOpts;
  regOpts.registerBased = true;
  ASSERT_TRUE(succeeded(runMixedMapping(*regMod, regOpts)));
  EXPECT_TRUE(succeeded(verify(*regMod)));
  regMod->walk([](hivm::VCastOp op) {
    EXPECT_TRUE(op->hasAttr("enable_overflow"));
    EXPECT_TRUE(op->hasAttr("enable_saturate"));
    EXPECT_TRUE(op->hasAttr(hivm::UnsignedModeAttr::name));
  });

  auto memMod = parseModule(ctx, kCastIR);
  ASSERT_TRUE(memMod);
  bishengir::DeviceMappingOptions memOpts;
  memOpts.registerBased = false;
  ASSERT_TRUE(succeeded(runMixedMapping(*memMod, memOpts)));
  EXPECT_TRUE(succeeded(verify(*memMod)));
  memMod->walk([](hivm::VCastOp op) {
    EXPECT_FALSE(op->hasAttr("enable_overflow"));
    EXPECT_FALSE(op->hasAttr("enable_saturate"));
    EXPECT_FALSE(op->hasAttr(hivm::UnsignedModeAttr::name));
  });
}

} // namespace
