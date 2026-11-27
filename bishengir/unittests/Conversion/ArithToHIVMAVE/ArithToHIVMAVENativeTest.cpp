//===- ArithToHIVMAVENativeTest.cpp - Native MLIR/HIVM cast lowering ------===//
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

#include "bishengir/Conversion/ArithToHIVMAVE/ArithToHIVMAVE.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Utils/NumericCastUtils.h"
#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "bishengir/Dialect/Utils/Util.h"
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

// Registers ONLY plain MLIR + HIVM + HIVMAVE dialects (no HFusion).
class ArithToHIVMAVENativeTest : public ::testing::Test {
protected:
  void SetUp() override {
    registry.insert<arith::ArithDialect, func::FuncDialect, math::MathDialect,
                    memref::MemRefDialect, vector::VectorDialect,
                    annotation::AnnotationDialect, hacc::HACCDialect,
                    hivm::HIVMDialect, hivmave::AVEDialect>();
    context = std::make_unique<MLIRContext>(registry);
    context->loadAllAvailableDialects();
  }

  OwningOpRef<ModuleOp> runPass(StringRef source) {
    auto module = parseSourceString<ModuleOp>(source, context.get());
    if (!module)
      return {};
    PassManager pm(context.get());
    pm.addNestedPass<func::FuncOp>(createArithToHIVMAVEConversionPass());
    if (failed(pm.run(*module)))
      return {};
    return module;
  }

  DialectRegistry registry;
  std::unique_ptr<MLIRContext> context;
};

TEST_F(ArithToHIVMAVENativeTest,
       RegBaseRoundModeUsesSourceAndDestinationTypes) {
  OpBuilder builder(context.get());
  using Mode = hivm::RoundMode;
  auto select = [](Type from, Type to) {
    return mlir::utils::selectRegBaseRoundMode<Mode>(from, to);
  };
  EXPECT_EQ(select(builder.getI16Type(), builder.getI8Type()),
            Mode::TRUNCWITHOVERFLOW);
  EXPECT_EQ(select(builder.getFloat8E4M3FNType(), builder.getI8Type()),
            Mode::RINT);
  EXPECT_EQ(select(builder.getF16Type(), builder.getFloat8E5M2Type()),
            Mode::RINT);
  EXPECT_EQ(select(builder.getF32Type(), builder.getI32Type()), Mode::TRUNC);
  EXPECT_EQ(select(builder.getI8Type(), builder.getI16Type()), Mode::RINT);
}

TEST_F(ArithToHIVMAVENativeTest, LowersNativeRoundModesAndSaturate) {
  auto module = runPass(R"mlir(
    module {
      func.func @native_casts(%f: vector<64xf32>, %h: vector<128xf16>)
          -> (vector<64xf16>, vector<64xi32>, vector<64xf32>,
              vector<64xf32>, vector<128xi8>)
          attributes {hivm.vector_function} {
        %0 = arith.truncf %f {enable_saturate = true,
                              round_mode = #hivm.round_mode<rint>}
            : vector<64xf32> to vector<64xf16>
        %1 = arith.fptosi %f {round_mode = #hivm.round_mode<trunc>}
            : vector<64xf32> to vector<64xi32>
        %2 = math.round %f {round_mode = #hivm.round_mode<floor>}
            : vector<64xf32>
        %3 = math.ceil %f : vector<64xf32>
        %4 = arith.fptoui %h {enable_saturate = true,
                              round_mode = #hivm.round_mode<round>}
            : vector<128xf16> to vector<128xi8>
        return %0, %1, %2, %3, %4
            : vector<64xf16>, vector<64xi32>, vector<64xf32>,
              vector<64xf32>, vector<128xi8>
      }
    }
  )mlir");
  ASSERT_TRUE(module.get());
  ASSERT_TRUE(succeeded(verify(*module)));

  bool sawTruncF = false;
  bool sawFPToSI = false;
  bool sawFPToUI = false;
  bool sawVtrcFloor = false;
  bool sawVtrcCeil = false;

  module->walk([&](Operation *op) {
    if (auto truncF = dyn_cast<hivmave::VFTruncFOp>(op)) {
      EXPECT_EQ(truncF.getRnd(), hivm::RoundMode::RINT);
      EXPECT_TRUE(truncF.getSat());
      sawTruncF = true;
    } else if (auto fpToSI = dyn_cast<hivmave::VFFpToSIntOp>(op)) {
      EXPECT_EQ(fpToSI.getRnd(), hivm::RoundMode::TRUNC);
      sawFPToSI = true;
    } else if (auto fpToUI = dyn_cast<hivmave::VFFpToUIntOp>(op)) {
      EXPECT_EQ(fpToUI.getRnd(), hivm::RoundMode::ROUND);
      EXPECT_TRUE(fpToUI.getSat());
      sawFPToUI = true;
    } else if (auto vtrc = dyn_cast<hivmave::VFVtrcOp>(op)) {
      if (vtrc.getRnd() == hivm::RoundMode::FLOOR)
        sawVtrcFloor = true;
      else if (vtrc.getRnd() == hivm::RoundMode::CEIL)
        sawVtrcCeil = true;
    }
  });

  EXPECT_TRUE(sawTruncF);
  EXPECT_TRUE(sawFPToSI);
  EXPECT_TRUE(sawFPToUI);
  EXPECT_TRUE(sawVtrcFloor);
  EXPECT_TRUE(sawVtrcCeil);
}

TEST_F(ArithToHIVMAVENativeTest, PreservesTruncIWrapAndSaturateSemantics) {
  auto module = runPass(R"mlir(
    module {
      func.func @trunci_boundaries(%v: vector<64xi32>)
          -> (vector<64xi8>, vector<64xi8>, vector<64xi8>)
          attributes {hivm.vector_function} {
        // Wrap truncation keeps low 8 bits via 0xFF mask.
        %wrap = arith.trunci %v {enable_saturate = false,
                                 round_mode = #hivm.round_mode<truncwithoverflow>,
                                 unsigned_mode = #hivm.unsigned_mode<si2si>}
            : vector<64xi32> to vector<64xi8>
        // Saturating ui2si uses u32->u8(sat)->f16->s8(sat), never vsitofp.
        %ui2si = arith.trunci %v {enable_saturate = true,
                                  round_mode = #hivm.round_mode<round>,
                                  unsigned_mode = #hivm.unsigned_mode<ui2si>}
            : vector<64xi32> to vector<64xi8>
        // Saturating si2ui clamps negatives to 0 via direct s32->u8(sat).
        %si2ui = arith.trunci %v {enable_saturate = true,
                                  round_mode = #hivm.round_mode<round>,
                                  unsigned_mode = #hivm.unsigned_mode<si2ui>}
            : vector<64xi32> to vector<64xi8>
        return %wrap, %ui2si, %si2ui
            : vector<64xi8>, vector<64xi8>, vector<64xi8>
      }
    }
  )mlir");
  ASSERT_TRUE(module.get());
  ASSERT_TRUE(succeeded(verify(*module)));

  bool sawWrapAnd = false;
  bool sawUI2SISat = false;
  bool sawSI2UISat = false;
  bool sawUnexpectedSIntToFp = false;

  module->walk([&](Operation *op) {
    if (isa<hivmave::VFAndOp>(op))
      sawWrapAnd = true;
    if (isa<hivmave::VFSIntToFpOp>(op))
      sawUnexpectedSIntToFp = true;
    if (auto truncI = dyn_cast<hivmave::VFTruncIOp>(op)) {
      if (truncI.getSat() && truncI.getUni() == hivm::UnsignedMode::UI2UI)
        sawUI2SISat = true;
      if (truncI.getSat() && truncI.getUni() == hivm::UnsignedMode::SI2UI)
        sawSI2UISat = true;
    }
  });

  EXPECT_TRUE(sawWrapAnd);
  EXPECT_TRUE(sawUI2SISat);
  EXPECT_TRUE(sawSI2UISat);
  EXPECT_FALSE(sawUnexpectedSIntToFp);
}

} // namespace
