//===- ToHIVMStandaloneDeviceMappingTest.cpp - Standalone ToHIVM tests ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Exercises bishengir::populateLinalgToHIVM without linking or registering the
// HFusion dialect or HFusion compatibility mapping library.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Conversion/ToHIVM/DeviceMapping.h"
#include "bishengir/Dialect/HIVM/IR/BlockSyncPolicy.h"
#include "mlir/IR/Diagnostics.h"

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/IR/HACC.h"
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

#include <atomic>
#include <thread>
#include <vector>

using namespace mlir;

namespace {

void registerStandaloneDialects(DialectRegistry &registry) {
  registry.insert<affine::AffineDialect, annotation::AnnotationDialect,
                  arith::ArithDialect, bufferization::BufferizationDialect,
                  func::FuncDialect, hacc::HACCDialect, hivm::HIVMDialect,
                  linalg::LinalgDialect, memref::MemRefDialect, scf::SCFDialect,
                  scope::ScopeDialect, tensor::TensorDialect>();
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

unsigned countLinalgOps(ModuleOp module) {
  unsigned count = 0;
  module.walk([&](Operation *op) {
    if (op->getDialect() && op->getDialect()->getNamespace() == "linalg")
      ++count;
  });
  return count;
}

LogicalResult runStandaloneMapping(ModuleOp module,
                                   bishengir::DeviceMappingOptions options) {
  RewritePatternSet patterns(module.getContext());
  ConversionTarget target(*module.getContext());
  bishengir::populateLinalgToHIVM(patterns, target, options);
  return applyPartialConversion(module, target, std::move(patterns));
}

TEST(ToHIVMStandaloneDeviceMappingTest, RawDeviceConversionSkipsHostMetadata) {
  DialectRegistry registry;
  registerStandaloneDialects(registry);
  MLIRContext context(registry);
  context.loadAllAvailableDialects();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    func.func @host() attributes {hacc.function_kind = #hacc.function_kind<HOST>, hivm.sync_at_compute_users = "host-only"} { return }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  ASSERT_TRUE(succeeded(bishengir::lowerToDevice(module->getOperation(), {})));
  auto fn = module->lookupSymbol<func::FuncOp>("host");
  EXPECT_TRUE(fn->getAttrOfType<StringAttr>(hivm::kSyncAtComputeUsers));
}

TEST(ToHIVMStandaloneDeviceMappingTest,
     ComputeUserSyncIsAnExplicitDeviceContract) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, hivm::HIVMDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    func.func @direct() attributes {hivm.sync_at_compute_users} { return }
    func.func @workspace() { return }
    func.func @malformed() attributes {hivm.sync_at_compute_users = "yes"} { return }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  auto direct =
      hivm::syncAtComputeUsers(module->lookupSymbol<func::FuncOp>("direct"));
  auto workspace =
      hivm::syncAtComputeUsers(module->lookupSymbol<func::FuncOp>("workspace"));
  ASSERT_TRUE(succeeded(direct) && succeeded(workspace));
  EXPECT_TRUE(*direct);
  EXPECT_FALSE(*workspace);

  bool diagnosed = false;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic &d) {
    diagnosed |= d.str().find("must be a unit attribute") != std::string::npos;
    return success();
  });
  EXPECT_TRUE(failed(hivm::syncAtComputeUsers(
      module->lookupSymbol<func::FuncOp>("malformed"))));
  EXPECT_TRUE(diagnosed);
}

TEST(ToHIVMStandaloneDeviceMappingTest, StandardElementwiseAndDataMovement) {
  DialectRegistry registry;
  registerStandaloneDialects(registry);
  MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();

  constexpr StringLiteral kIR = R"mlir(
module {
  func.func @ordinary_linalg(
      %a: tensor<8x16xf32>, %b: tensor<8x16xf32>, %s: f32,
      %v: tensor<16xf32>, %out: tensor<8x16xf32>, %t_out: tensor<16x8xf32>)
      -> (tensor<8x16xf32>, tensor<16x8xf32>) {
    %e0 = linalg.elemwise_unary {fun = #linalg.unary_fn<exp>}
        ins(%a : tensor<8x16xf32>) outs(%out : tensor<8x16xf32>) -> tensor<8x16xf32>
    %e1 = linalg.elemwise_unary {fun = #linalg.unary_fn<negf>}
        ins(%e0 : tensor<8x16xf32>) outs(%out : tensor<8x16xf32>) -> tensor<8x16xf32>
    %e2 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>}
        ins(%s, %e1 : f32, tensor<8x16xf32>) outs(%out : tensor<8x16xf32>) -> tensor<8x16xf32>
    %brc = linalg.broadcast ins(%v : tensor<16xf32>) outs(%out : tensor<8x16xf32>)
        dimensions = [0]
    %sum = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>}
        ins(%e2, %brc : tensor<8x16xf32>, tensor<8x16xf32>) outs(%out : tensor<8x16xf32>) -> tensor<8x16xf32>
    %filled = linalg.fill ins(%s : f32) outs(%out : tensor<8x16xf32>) -> tensor<8x16xf32>
    %copied = linalg.copy ins(%sum : tensor<8x16xf32>) outs(%filled : tensor<8x16xf32>) -> tensor<8x16xf32>
    %tr = linalg.transpose ins(%copied : tensor<8x16xf32>) outs(%t_out : tensor<16x8xf32>)
        permutation = [1, 0]
    annotation.mark %tr {transpose_without_align} : tensor<16x8xf32>
    return %copied, %tr : tensor<8x16xf32>, tensor<16x8xf32>
  }
}
)mlir";

  auto module = parseModule(ctx, kIR);
  ASSERT_TRUE(module);
  ASSERT_TRUE(succeeded(
      runStandaloneMapping(*module, bishengir::DeviceMappingOptions{})));
  EXPECT_TRUE(succeeded(verify(*module)));
  EXPECT_EQ(countLinalgOps(*module), 0u);
  EXPECT_EQ(countOps<hivm::VExpOp>(*module), 1u);
  EXPECT_EQ(countOps<hivm::VMulOp>(*module), 2u);
  EXPECT_EQ(countOps<hivm::VAddOp>(*module), 1u);
  EXPECT_EQ(countOps<hivm::VBrcOp>(*module), 2u);
  EXPECT_EQ(countOps<hivm::CopyOp>(*module), 1u);
  EXPECT_EQ(countOps<hivm::VTransposeOp>(*module), 1u);

  module->walk(
      [](hivm::VTransposeOp trOp) { EXPECT_TRUE(trOp.getDisableAlign()); });
}

TEST(ToHIVMStandaloneDeviceMappingTest, UnsignedBinaryTargetDifferentiation) {
  DialectRegistry registry;
  registerStandaloneDialects(registry);
  MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();

  constexpr StringLiteral kIR = R"mlir(
module {
  func.func @unsigned_binary(%a: tensor<16xi32>, %b: tensor<16xi32>, %out: tensor<16xi32>)
      -> (tensor<16xi32>, tensor<16xi32>, tensor<16xi32>) {
    %0 = linalg.elemwise_binary {fun = #linalg.binary_fn<div_unsigned>}
        ins(%a, %b : tensor<16xi32>, tensor<16xi32>) outs(%out : tensor<16xi32>) -> tensor<16xi32>
    %1 = linalg.elemwise_binary {fun = #linalg.binary_fn<max_unsigned>}
        ins(%a, %b : tensor<16xi32>, tensor<16xi32>) outs(%out : tensor<16xi32>) -> tensor<16xi32>
    %2 = linalg.elemwise_binary {fun = #linalg.binary_fn<min_unsigned>}
        ins(%a, %b : tensor<16xi32>, tensor<16xi32>) outs(%out : tensor<16xi32>) -> tensor<16xi32>
    return %0, %1, %2 : tensor<16xi32>, tensor<16xi32>, tensor<16xi32>
  }
}
)mlir";

  auto regMod = parseModule(ctx, kIR);
  ASSERT_TRUE(regMod);
  bishengir::DeviceMappingOptions regOpts;
  regOpts.registerBased = true;
  ASSERT_TRUE(succeeded(runStandaloneMapping(*regMod, regOpts)));
  EXPECT_TRUE(succeeded(verify(*regMod)));
  regMod->walk([](hivm::VDivOp op) { EXPECT_FALSE(op.getIsSigned()); });
  regMod->walk([](hivm::VMaxOp op) { EXPECT_FALSE(op.getIsSigned()); });
  regMod->walk([](hivm::VMinOp op) { EXPECT_FALSE(op.getIsSigned()); });

  auto memMod = parseModule(ctx, kIR);
  ASSERT_TRUE(memMod);
  bishengir::DeviceMappingOptions memOpts;
  memOpts.registerBased = false;
  ASSERT_TRUE(succeeded(runStandaloneMapping(*memMod, memOpts)));
  EXPECT_TRUE(succeeded(verify(*memMod)));
  EXPECT_EQ(countOps<hivm::VDivOp>(*memMod), 0u);
  EXPECT_EQ(countOps<hivm::VMinOp>(*memMod), 0u);
  EXPECT_EQ(countOps<hivm::VMaxOp>(*memMod), 0u);
  EXPECT_EQ(countOps<arith::DivUIOp>(*memMod), 1u);
  EXPECT_EQ(countOps<arith::MinUIOp>(*memMod), 1u);
  EXPECT_EQ(countOps<arith::MaxUIOp>(*memMod), 1u);
}

TEST(ToHIVMStandaloneDeviceMappingTest, ReductionTargetAndMixedPrecision) {
  DialectRegistry registry;
  registerStandaloneDialects(registry);
  MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();

  constexpr StringLiteral kMaxUIReduce = R"mlir(
module {
  func.func @reduce_maxui(%src: tensor<8x16xi32>, %init: tensor<8xi32>) -> tensor<8xi32> {
    %neutral = arith.constant 0 : i32
    %zeros = linalg.fill ins(%neutral : i32) outs(%init : tensor<8xi32>) -> tensor<8xi32>
    %0 = linalg.reduce ins(%src : tensor<8x16xi32>) outs(%zeros : tensor<8xi32>) dimensions = [1] {already_initialize_init}
      (%in: i32, %acc: i32) {
        %m = arith.maxui %in, %acc : i32
        linalg.yield %m : i32
      }
    return %0 : tensor<8xi32>
  }
}
)mlir";

  // Unsigned integer reduction succeeds on register-based targets.
  auto regMod = parseModule(ctx, kMaxUIReduce);
  ASSERT_TRUE(regMod);
  bishengir::DeviceMappingOptions regOpts;
  regOpts.registerBased = true;
  ASSERT_TRUE(succeeded(runStandaloneMapping(*regMod, regOpts)));
  EXPECT_TRUE(succeeded(verify(*regMod)));
  ASSERT_EQ(countOps<hivm::VReduceOp>(*regMod), 1u);
  regMod->walk([](hivm::VReduceOp op) {
    EXPECT_EQ(op.getArith().getReduceOp(), hivm::ReduceOperation::max);
    EXPECT_TRUE(op.getUnsignedSrc());
    EXPECT_TRUE(op->hasAttr("already_initialize_init"));
  });

  // MemBase keeps unsigned comparisons in the scalar region.
  auto memMod = parseModule(ctx, kMaxUIReduce);
  ASSERT_TRUE(memMod);
  bishengir::DeviceMappingOptions memOpts;
  memOpts.registerBased = false;
  ASSERT_TRUE(succeeded(runStandaloneMapping(*memMod, memOpts)));
  EXPECT_EQ(countOps<arith::MaxUIOp>(*memMod), 1u);

  // A mixed-precision combiner accumulates in f32.
  constexpr StringLiteral kMixedPrecisionReduce = R"mlir(
module {
  func.func @reduce_mixed_precision(%src: tensor<8x16xf16>, %init: tensor<8xf32>) -> tensor<8xf32> {
    %0 = linalg.reduce ins(%src : tensor<8x16xf16>) outs(%init : tensor<8xf32>) dimensions = [1]
      (%in: f16, %acc: f32) {
        %ext = arith.extf %in : f16 to f32
        %sum = arith.addf %ext, %acc : f32
        linalg.yield %sum : f32
      }
    return %0 : tensor<8xf32>
  }
}
)mlir";

  auto mixedReduceMod = parseModule(ctx, kMixedPrecisionReduce);
  ASSERT_TRUE(mixedReduceMod);
  ASSERT_TRUE(succeeded(runStandaloneMapping(*mixedReduceMod, regOpts)));
  EXPECT_EQ(countOps<arith::ExtFOp>(*mixedReduceMod), 1u);
  EXPECT_EQ(countOps<arith::AddFOp>(*mixedReduceMod), 1u);

  // The standard named operation casts both inputs before the f32 addition.
  constexpr StringLiteral kMixedPrecisionElemwise = R"mlir(
module {
  func.func @mixed_elemwise(%a: tensor<8xf16>, %b: tensor<8xf16>, %out: tensor<8xf32>) -> tensor<8xf32> {
    %0 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>}
        ins(%a, %b : tensor<8xf16>, tensor<8xf16>) outs(%out : tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
)mlir";

  auto mixedElemMod = parseModule(ctx, kMixedPrecisionElemwise);
  ASSERT_TRUE(mixedElemMod);
  ASSERT_TRUE(succeeded(runStandaloneMapping(*mixedElemMod, memOpts)));
  EXPECT_EQ(countOps<arith::ExtFOp>(*mixedElemMod), 2u);
  EXPECT_EQ(countOps<arith::AddFOp>(*mixedElemMod), 1u);
}

TEST(ToHIVMStandaloneDeviceMappingTest, MatmulModesAccumulatorsAndTargets) {
  DialectRegistry registry;
  registerStandaloneDialects(registry);
  MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();

  // CoreOp mapping: mixed-precision matmul and transpose_a/transpose_b.
  constexpr StringLiteral kCoreOpIR = R"mlir(
module {
  func.func @core_matmul(%a: memref<16x32xf16>, %b: memref<32x64xf16>,
                         %at: memref<32x16xf16>, %bt: memref<64x32xf16>,
                         %c: memref<16x64xf32>) {
    linalg.matmul ins(%a, %b : memref<16x32xf16>, memref<32x64xf16>) outs(%c : memref<16x64xf32>)
    linalg.matmul_transpose_a ins(%at, %b : memref<32x16xf16>, memref<32x64xf16>) outs(%c : memref<16x64xf32>)
    linalg.matmul_transpose_b ins(%a, %bt : memref<16x32xf16>, memref<64x32xf16>) outs(%c : memref<16x64xf32>)
    return
  }
}
)mlir";

  auto coreMod = parseModule(ctx, kCoreOpIR);
  ASSERT_TRUE(coreMod);
  bishengir::DeviceMappingOptions coreOpts{bishengir::MatmulMapping::CoreOp,
                                           /*registerBased=*/false};
  ASSERT_TRUE(succeeded(runStandaloneMapping(*coreMod, coreOpts)));
  EXPECT_TRUE(succeeded(verify(*coreMod)));
  EXPECT_EQ(countOps<hivm::MatmulOp>(*coreMod), 3u);

  // MacroInstruction mapping: in-place accumulation vs zero-fill init inside
  // scope.scope, plus transpose absorption difference between mem/reg targets.
  constexpr StringLiteral kMacroIR = R"mlir(
module {
  func.func @macro_matmul(%a_t_src: tensor<32x16xf16>, %b: tensor<32x64xf16>,
                          %live_acc: tensor<16x64xf32>) -> (tensor<16x64xf32>, tensor<16x64xf32>) {
    %a_empty = tensor.empty() : tensor<16x32xf16>
    %a = linalg.transpose ins(%a_t_src : tensor<32x16xf16>) outs(%a_empty : tensor<16x32xf16>)
        permutation = [1, 0]
    %res_accum = linalg.matmul {input_precision = "hf32"}
        ins(%a, %b : tensor<16x32xf16>, tensor<32x64xf16>)
        outs(%live_acc : tensor<16x64xf32>) -> tensor<16x64xf32>
    %res_zero = scope.scope : () -> tensor<16x64xf32> {
      %cst = arith.constant 0.0 : f32
      %empty = tensor.empty() : tensor<16x64xf32>
      %zero = linalg.fill ins(%cst : f32) outs(%empty : tensor<16x64xf32>) -> tensor<16x64xf32>
      %m = linalg.matmul ins(%a, %b : tensor<16x32xf16>, tensor<32x64xf16>)
          outs(%zero : tensor<16x64xf32>) -> tensor<16x64xf32>
      scope.return %m : tensor<16x64xf32>
    }
    return %res_accum, %res_zero : tensor<16x64xf32>, tensor<16x64xf32>
  }
}
)mlir";

  auto macroMemMod = parseModule(ctx, kMacroIR);
  ASSERT_TRUE(macroMemMod);
  bishengir::DeviceMappingOptions macroMemOpts{
      bishengir::MatmulMapping::MacroInstruction, /*registerBased=*/false};
  ASSERT_TRUE(succeeded(runStandaloneMapping(*macroMemMod, macroMemOpts)));
  EXPECT_TRUE(succeeded(verify(*macroMemMod)));
  ASSERT_EQ(countOps<hivm::MmadL1Op>(*macroMemMod), 2u);

  unsigned sawFalseInit = 0;
  unsigned sawTrueInit = 0;
  unsigned sawHF32 = 0;
  macroMemMod->walk([&](hivm::MmadL1Op mmad) {
    EXPECT_TRUE(mmad->hasAttr("a_transpose"));
    if (mmad->hasAttr("enable_HF32"))
      ++sawHF32;
    if (auto cst =
            mmad.getInitCondition().getDefiningOp<arith::ConstantIntOp>()) {
      APInt bit = cast<IntegerAttr>(cst.getValue()).getValue();
      ASSERT_EQ(bit.getBitWidth(), 1u);
      if (bit.isZero())
        ++sawFalseInit;
      else if (bit.isOne())
        ++sawTrueInit;
    }
  });
  EXPECT_EQ(sawFalseInit, 1u);
  EXPECT_EQ(sawTrueInit, 1u);
  EXPECT_EQ(sawHF32, 1u);

  // On register-based targets, transpose is emitted as hivm.hir.vtranspose and
  // not absorbed into a_transpose.
  auto macroRegMod = parseModule(ctx, kMacroIR);
  ASSERT_TRUE(macroRegMod);
  bishengir::DeviceMappingOptions macroRegOpts{
      bishengir::MatmulMapping::MacroInstruction, /*registerBased=*/true};
  ASSERT_TRUE(succeeded(runStandaloneMapping(*macroRegMod, macroRegOpts)));
  EXPECT_TRUE(succeeded(verify(*macroRegMod)));
  EXPECT_EQ(countOps<hivm::VTransposeOp>(*macroRegMod), 1u);
  macroRegMod->walk(
      [](hivm::MmadL1Op mmad) { EXPECT_FALSE(mmad->hasAttr("a_transpose")); });

  // MMAD consumes signed inputs on this target. Preserve unsigned extension in
  // the original scalar region.
  constexpr StringLiteral kUnsignedIntMatmul = R"mlir(
module {
  func.func @unsigned_int_matmul(%a: tensor<16x32xi8>, %b: tensor<32x64xi8>,
                                 %c: tensor<16x64xi32>) -> tensor<16x64xi32> {
    %r = linalg.matmul {cast = #linalg.type_fn<cast_unsigned>}
        ins(%a, %b : tensor<16x32xi8>, tensor<32x64xi8>)
        outs(%c : tensor<16x64xi32>) -> tensor<16x64xi32>
    return %r : tensor<16x64xi32>
  }
}
)mlir";

  auto unsignedMatmulMod = parseModule(ctx, kUnsignedIntMatmul);
  ASSERT_TRUE(unsignedMatmulMod);
  ASSERT_TRUE(
      succeeded(runStandaloneMapping(*unsignedMatmulMod, macroMemOpts)));
  EXPECT_EQ(countOps<hivm::MmadL1Op>(*unsignedMatmulMod), 0u);
  EXPECT_EQ(countOps<arith::ExtUIOp>(*unsignedMatmulMod), 2u);
}

TEST(ToHIVMStandaloneDeviceMappingTest,
     ModifiedNamedBodiesKeepTheActualArithmetic) {
  DialectRegistry registry;
  registerStandaloneDialects(registry);
  MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();
  auto module = parseModule(ctx, R"mlir(
    func.func @changed(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>,
                       %acc: tensor<4x4xf32>) -> tensor<4x4xf32> {
      %mm = linalg.matmul ins(%a, %b : tensor<4x4xf32>, tensor<4x4xf32>)
          outs(%acc : tensor<4x4xf32>) -> tensor<4x4xf32>
      %sum = linalg.elemwise_binary {fun = #linalg.binary_fn<add>}
          ins(%mm, %b : tensor<4x4xf32>, tensor<4x4xf32>)
          outs(%acc : tensor<4x4xf32>) -> tensor<4x4xf32>
      return %sum : tensor<4x4xf32>
    }
  )mlir");
  ASSERT_TRUE(module);
  auto negateInput = [](Operation *op) {
    OpBuilder builder(op);
    op->setOperand(
        0, builder.create<arith::NegFOp>(op->getLoc(), op->getOperand(0)));
  };
  module->walk([&](arith::MulFOp op) { negateInput(op); });
  module->walk([&](arith::AddFOp op) {
    if (op->getParentOfType<linalg::ElemwiseBinaryOp>())
      negateInput(op);
  });
  ASSERT_TRUE(succeeded(verify(*module)));
  ASSERT_TRUE(succeeded(runStandaloneMapping(
      *module, {bishengir::MatmulMapping::MacroInstruction, false})));
  EXPECT_EQ(countOps<hivm::MmadL1Op>(*module), 0u);
  EXPECT_EQ(countOps<hivm::VAddOp>(*module), 0u);
  EXPECT_EQ(countOps<arith::NegFOp>(*module), 2u);
}

TEST(ToHIVMStandaloneDeviceMappingTest,
     ExplicitMapsReachDeviceAndScalarContractions) {
  DialectRegistry registry;
  registerStandaloneDialects(registry);
  MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();
  auto module = parseModule(ctx, R"mlir(
    #at = affine_map<(m,n,k) -> (k,m)>
    #b = affine_map<(m,n,k) -> (k,n)>
    #c = affine_map<(m,n,k) -> (m,n)>
    module {
      func.func @hardware(%a: tensor<4x4xf16>, %b: tensor<4x4xf16>,
                          %c: tensor<4x4xf32>) -> tensor<4x4xf32> {
        %r = linalg.matmul {indexing_maps = [#at, #b, #c]}
            ins(%a, %b : tensor<4x4xf16>, tensor<4x4xf16>)
            outs(%c : tensor<4x4xf32>) -> tensor<4x4xf32>
        return %r : tensor<4x4xf32>
      }
      func.func @scalar(%a: tensor<4x4xi8>, %b: tensor<4x4xi8>,
                        %c: tensor<4x4xi32>) -> tensor<4x4xi32> {
        %r = linalg.matmul {indexing_maps = [#at, #b, #c], cast = #linalg.type_fn<cast_unsigned>}
            ins(%a, %b : tensor<4x4xi8>, tensor<4x4xi8>)
            outs(%c : tensor<4x4xi32>) -> tensor<4x4xi32>
        return %r : tensor<4x4xi32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  ASSERT_TRUE(succeeded(runStandaloneMapping(
      *module, {bishengir::MatmulMapping::MacroInstruction, false})));
  ASSERT_TRUE(succeeded(verify(*module)));
  ASSERT_EQ(countOps<hivm::MmadL1Op>(*module), 1u);
  module->walk(
      [](hivm::MmadL1Op mm) { EXPECT_TRUE(mm->hasAttr("a_transpose")); });
  auto function = module->lookupSymbol<func::FuncOp>("scalar");
  unsigned reads = 0;
  function.walk([&](tensor::ExtractOp load) {
    if (load.getTensor() != function.getArgument(0))
      return;
    ++reads;
    auto k = load->getParentOfType<scf::ForOp>();
    ASSERT_TRUE(k);
    auto n = k->getParentOfType<scf::ForOp>();
    ASSERT_TRUE(n);
    auto m = n->getParentOfType<scf::ForOp>();
    ASSERT_TRUE(m);
    EXPECT_EQ(load.getIndices()[0], k.getInductionVar());
    EXPECT_EQ(load.getIndices()[1], m.getInductionVar());
  });
  EXPECT_EQ(reads, 1u);
}

TEST(ToHIVMStandaloneDeviceMappingTest, FP8ConversionsStayInVectorCompute) {
  DialectRegistry registry;
  registerStandaloneDialects(registry);
  MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();
  auto module = parseModule(ctx, R"mlir(
    #id = affine_map<(i) -> (i)>
    module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
      func.func @cast(%s: f32, %x: tensor<?xbf16>, %dest: tensor<?xf8E5M2>,
                      %y: tensor<?xf8E4M3FN>) -> (f8E4M3FN, tensor<?xf8E5M2>, tensor<?xf16>, f16) {
        %a = arith.truncf %s to_nearest_even : f32 to f8E4M3FN
        %b = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
            ins(%x : tensor<?xbf16>) outs(%dest : tensor<?xf8E5M2>) {
          ^bb0(%v: bf16, %unused: f8E5M2):
            %r = arith.truncf %v : bf16 to f8E5M2
            linalg.yield %r : f8E5M2
        } -> tensor<?xf8E5M2>
        %c = arith.extf %y : tensor<?xf8E4M3FN> to tensor<?xf16>
        %d = arith.truncf %s : f32 to f16
        return %a, %b, %c, %d : f8E4M3FN, tensor<?xf8E5M2>, tensor<?xf16>, f16
      }
      func.func @host(%v: f32) -> f8E5M2 attributes {hacc.function_kind = #hacc.function_kind<HOST>} {
        %r = arith.truncf %v : f32 to f8E5M2
        return %r : f8E5M2
      }
    })mlir");
  ASSERT_TRUE(module);
  ASSERT_TRUE(succeeded(
      runStandaloneMapping(*module, {bishengir::MatmulMapping::CoreOp, true})));
  ASSERT_TRUE(succeeded(verify(*module)));
  EXPECT_EQ(countOps<hivm::VCastOp>(*module), 5u);
  EXPECT_EQ(countOps<scf::ForOp>(*module), 0u);
  EXPECT_EQ(countOps<arith::TruncFOp>(*module), 2u);
  auto function = module->lookupSymbol<func::FuncOp>("cast");
  auto ret = cast<func::ReturnOp>(function.front().getTerminator());
  auto scalar = ret.getOperand(0).getDefiningOp<tensor::ExtractOp>();
  ASSERT_TRUE(scalar);
  EXPECT_TRUE(scalar.getTensor().getDefiningOp<hivm::VCastOp>());
  for (unsigned index : {1u, 2u}) {
    auto outer = ret.getOperand(index).getDefiningOp<hivm::VCastOp>();
    ASSERT_TRUE(outer);
    EXPECT_EQ(outer.getRoundMode(), hivm::RoundMode::RINT);
    auto bridge = outer->getOperand(0).getDefiningOp<hivm::VCastOp>();
    ASSERT_TRUE(bridge);
    EXPECT_TRUE(cast<RankedTensorType>(bridge->getResult(0).getType())
                    .getElementType()
                    .isF32());
  }
}

TEST(ToHIVMStandaloneDeviceMappingTest, FP8RejectsUnsupportedRounding) {
  DialectRegistry registry;
  registerStandaloneDialects(registry);
  MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();
  auto module = parseModule(ctx, R"mlir(
    func.func @non_rne(%a: f32) -> f8E4M3FN {
      %r = arith.truncf %a toward_zero : f32 to f8E4M3FN
      return %r : f8E4M3FN
    })mlir");
  ASSERT_TRUE(module);
  bool diagnosed = false;
  ScopedDiagnosticHandler handler(&ctx, [&](Diagnostic &diag) {
    diagnosed |=
        diag.str().find("requires round-to-nearest-even") != std::string::npos;
    return success();
  });
  EXPECT_TRUE(failed(
      runStandaloneMapping(*module, {bishengir::MatmulMapping::CoreOp, true})));
  EXPECT_TRUE(diagnosed);
}

TEST(ToHIVMStandaloneDeviceMappingTest, ForeignNumericAttrRejectedStandalone) {
  DialectRegistry registry;
  registerStandaloneDialects(registry);
  MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();

  constexpr StringLiteral kForeignAttrIR = R"mlir(
module {
  func.func @foreign_attr(%a: tensor<8xf32>, %b: tensor<8xf32>, %out: tensor<8xf32>)
      -> tensor<8xf32> {
    %0 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>, round_mode = "floor"}
        ins(%a, %b : tensor<8xf32>, tensor<8xf32>) outs(%out : tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
)mlir";

  auto module = parseModule(ctx, kForeignAttrIR);
  ASSERT_TRUE(module);
  EXPECT_TRUE(
      failed(runStandaloneMapping(*module, bishengir::DeviceMappingOptions{})));
}

TEST(ToHIVMStandaloneDeviceMappingTest, InterleavedAndConcurrentTargetSafety) {
  DialectRegistry registry;
  registerStandaloneDialects(registry);
  MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();

  constexpr StringLiteral kReduceMaxUI = R"mlir(
module {
  func.func @reduce_maxui(%src: tensor<8x16xi32>, %init: tensor<8xi32>) -> tensor<8xi32> {
    %neutral = arith.constant 0 : i32
    %zeros = linalg.fill ins(%neutral : i32) outs(%init : tensor<8xi32>) -> tensor<8xi32>
    %0 = linalg.reduce ins(%src : tensor<8x16xi32>) outs(%zeros : tensor<8xi32>) dimensions = [1]
      (%in: i32, %acc: i32) {
        %m = arith.maxui %in, %acc : i32
        linalg.yield %m : i32
      }
    return %0 : tensor<8xi32>
  }
}
)mlir";

  // Populate regbase first, then membase on the same thread before applying
  // either pattern set. Neither may contaminate the other.
  RewritePatternSet regPatterns(&ctx);
  ConversionTarget regTarget(ctx);
  bishengir::populateLinalgToHIVM(
      regPatterns, regTarget,
      bishengir::DeviceMappingOptions{bishengir::MatmulMapping::CoreOp,
                                      /*registerBased=*/true});

  RewritePatternSet memPatterns(&ctx);
  ConversionTarget memTarget(ctx);
  bishengir::populateLinalgToHIVM(
      memPatterns, memTarget,
      bishengir::DeviceMappingOptions{bishengir::MatmulMapping::CoreOp,
                                      /*registerBased=*/false});

  auto regMod = parseModule(ctx, kReduceMaxUI);
  ASSERT_TRUE(regMod);
  auto memMod = parseModule(ctx, kReduceMaxUI);
  ASSERT_TRUE(memMod);
  auto matchesTarget = [](ModuleOp module, bool registerBased) {
    if (failed(verify(module)) || countOps<linalg::ReduceOp>(module))
      return false;
    unsigned vectorMax = 0;
    module.walk([&](hivm::VReduceOp op) {
      if (op.getUnsignedSrc() &&
          op.getArith().getReduceOp() == hivm::ReduceOperation::max)
        ++vectorMax;
    });
    if (registerBased)
      return vectorMax == 1 && countOps<hivm::VReduceOp>(module) == 1 &&
             countOps<arith::MaxUIOp>(module) == 0;
    return countOps<hivm::VReduceOp>(module) == 0 &&
           countOps<scf::ForOp>(module) > 0 &&
           countOps<arith::MaxUIOp>(module) == 1;
  };
  ASSERT_TRUE(succeeded(
      applyPartialConversion(*regMod, regTarget, std::move(regPatterns))));
  ASSERT_TRUE(succeeded(
      applyPartialConversion(*memMod, memTarget, std::move(memPatterns))));
  EXPECT_TRUE(matchesTarget(*regMod, true));
  EXPECT_TRUE(matchesTarget(*memMod, false));

  // Multi-threaded concurrent conversions with alternating targets.
  std::atomic<unsigned> failures{0};
  std::vector<std::thread> workers;
  for (int t = 0; t < 4; ++t) {
    workers.emplace_back([t, &failures, &matchesTarget, kReduceMaxUI]() {
      DialectRegistry localRegistry;
      registerStandaloneDialects(localRegistry);
      MLIRContext localCtx(localRegistry);
      localCtx.loadAllAvailableDialects();
      const bool isReg = (t % 2 == 0);
      for (int iter = 0; iter < 8; ++iter) {
        auto mod = parseSourceString<ModuleOp>(kReduceMaxUI, &localCtx);
        if (!mod) {
          ++failures;
          return;
        }
        bishengir::DeviceMappingOptions opts;
        opts.registerBased = isReg;
        LogicalResult res = runStandaloneMapping(*mod, opts);
        if (failed(res) || !matchesTarget(*mod, isReg))
          ++failures;
      }
    });
  }
  for (auto &w : workers)
    w.join();
  EXPECT_EQ(failures.load(), 0u);
}

} // namespace
