//===- ArithToHIVMAVECompatTest.cpp - Legacy HFusion attr compat tests ----===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Compat/HFusion/CompilerInterfaces.h"
#include "bishengir/Conversion/ArithToHIVMAVE/ArithToHIVMAVE.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Utils/NumericCastUtils.h"
#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "mlir/Pass/Pass.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"

#include "gtest/gtest.h"

#include <memory>

using namespace mlir;

namespace {

constexpr StringLiteral kLegacyCastModule = R"mlir(
module {
  func.func @legacy_casts(%f: vector<64xf32>, %v: vector<64xi32>)
      -> (vector<64xi32>, vector<64xi8>, vector<64xf32>)
      attributes {hivm.vector_function} {
    %0 = arith.fptosi %f {round_mode = #hfusion.round_mode<trunc>}
        : vector<64xf32> to vector<64xi32>
    %1 = arith.trunci %v {enable_saturate = true,
                          round_mode = #hfusion.round_mode<round>,
                          unsigned_mode = #hfusion.unsigned_mode<ui2si>}
        : vector<64xi32> to vector<64xi8>
    %2 = math.round %f {round_mode = #hfusion.round_mode<floor>}
        : vector<64xf32>
    return %0, %1, %2 : vector<64xi32>, vector<64xi8>, vector<64xf32>
  }
}
)mlir";

TEST(ArithToHIVMAVECompatTest, LegacyHFusionAttrsRequireCompatExtension) {
  DialectRegistry registry;
  registry.insert<arith::ArithDialect, func::FuncDialect, math::MathDialect,
                  memref::MemRefDialect, vector::VectorDialect,
                  annotation::AnnotationDialect, hacc::HACCDialect,
                  hfusion::HFusionDialect, hivm::HIVMDialect,
                  hivmave::AVEDialect>();
  // Deliberately omit
  // bishengir::compat::registerHFusionCompilerInterfaces(registry).
  MLIRContext context(registry);
  context.loadAllAvailableDialects();

  auto module = parseSourceString<ModuleOp>(kLegacyCastModule, &context);
  ASSERT_TRUE(module.get());

  // Legacy attributes must fail decoding instead of silently falling back to
  // default ROUND/SI2SI semantics.
  module->walk([&](arith::FPToSIOp op) {
    EXPECT_TRUE(failed(hivm::resolveNumericRoundMode(op.getOperation())));
  });
  module->walk([&](arith::TruncIOp op) {
    EXPECT_TRUE(failed(hivm::resolveNumericUnsignedMode(op.getOperation())));
  });
  PassManager pm(&context);
  pm.addNestedPass<func::FuncOp>(createArithToHIVMAVEConversionPass());
  EXPECT_TRUE(failed(pm.run(*module)));
}

TEST(ArithToHIVMAVECompatTest, CompatExtensionDecodesLegacyHFusionAttrs) {
  DialectRegistry registry;
  registry.insert<arith::ArithDialect, func::FuncDialect, math::MathDialect,
                  memref::MemRefDialect, vector::VectorDialect,
                  annotation::AnnotationDialect, hacc::HACCDialect,
                  hfusion::HFusionDialect, hivm::HIVMDialect,
                  hivmave::AVEDialect>();
  bishengir::compat::registerHFusionCompilerInterfaces(registry);
  MLIRContext context(registry);
  context.loadAllAvailableDialects();

  auto module = parseSourceString<ModuleOp>(kLegacyCastModule, &context);
  ASSERT_TRUE(module.get());

  PassManager pm(&context);
  pm.addNestedPass<func::FuncOp>(createArithToHIVMAVEConversionPass());
  ASSERT_TRUE(succeeded(pm.run(*module)));
  ASSERT_TRUE(succeeded(verify(*module)));

  bool sawTruncFpToSi = false;
  bool sawUI2SISat = false;
  bool sawFloorVtrc = false;
  module->walk([&](Operation *op) {
    if (auto fpToSI = dyn_cast<hivmave::VFFpToSIntOp>(op)) {
      if (fpToSI.getRnd() == hivm::RoundMode::TRUNC)
        sawTruncFpToSi = true;
    } else if (auto truncI = dyn_cast<hivmave::VFTruncIOp>(op)) {
      if (truncI.getSat() && truncI.getUni() == hivm::UnsignedMode::UI2UI)
        sawUI2SISat = true;
    } else if (auto vtrc = dyn_cast<hivmave::VFVtrcOp>(op)) {
      if (vtrc.getRnd() == hivm::RoundMode::FLOOR)
        sawFloorVtrc = true;
    }
  });

  EXPECT_TRUE(sawTruncFpToSi);
  EXPECT_TRUE(sawUI2SISat);
  EXPECT_TRUE(sawFloorVtrc);
}

} // namespace
