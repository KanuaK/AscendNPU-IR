//===- HFusionToHIVM.cpp - HFusion to HIVM dialect conversion -------------===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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
//
// This file implements the legacy convert-hfusion-to-hivm pass by composing
// the standard Linalg-to-HIVM device mapping with the HFusion compatibility
// mapping inside a single partial conversion transaction.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Conversion/HFusionToHIVM/HFusionToHIVM.h"
#include "bishengir/Compat/HFusion/DeviceMapping.h"
#include "bishengir/Conversion/HFusionToHIVM/HFusionToHIVMPass.h"
#include "bishengir/Conversion/ToHIVM/DeviceMapping.h"
#include "bishengir/Conversion/ToHIVM/Utils.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir {
#define GEN_PASS_DEF_CONVERTHFUSIONTOHIVM
#include "bishengir/Conversion/Passes.h.inc"
} // namespace mlir

using namespace mlir;

namespace {

bishengir::DeviceMappingOptions
toDeviceMappingOptions(const ConvertHFusionToHIVMOptions &options,
                       bool registerBased) {
  bishengir::DeviceMappingOptions deviceOptions;
  deviceOptions.matmul = (options.mmMapMode == hfusion::MmMapMode::MacroInstr)
                             ? bishengir::MatmulMapping::MacroInstruction
                             : bishengir::MatmulMapping::CoreOp;
  deviceOptions.registerBased = registerBased;
  return deviceOptions;
}

struct ConvertHFusionToHIVMPass
    : public impl::ConvertHFusionToHIVMBase<ConvertHFusionToHIVMPass> {
public:
  using Base::Base;

  void getDependentDialects(DialectRegistry &registry) const override {
    Base::getDependentDialects(registry);
    hacc::func_ext::registerHACCDialectExtension(registry);
  }

  void runOnOperation() override {
    bishengir::DeviceConversionOptions options;
    options.matmul = mmMapMode == hfusion::MmMapMode::MacroInstr
                         ? bishengir::MatmulMapping::MacroInstruction
                         : bishengir::MatmulMapping::CoreOp;
    options.enableUbufSaving = isEnableUbufSaving;
    options.disableSizeAlignForCast = isDisableSizeAlignForCast;
    if (failed(bishengir::lowerToDevice(
            getOperation(), options, bishengir::compat::populateHFusionToHIVM)))
      signalPassFailure();
  }
};

} // namespace

void mlir::populateReductionPatternsAndLegality(RewritePatternSet &patterns,
                                                ConversionTarget &target,
                                                bool isRegBasedArch) {
  bishengir::DeviceMappingOptions deviceOptions;
  deviceOptions.registerBased = isRegBasedArch;
  target.addIllegalOp<linalg::ReduceOp, hfusion::ReduceWithIndexOp>();
  bishengir::to_hivm::populateLinalgReductionPatterns(patterns, deviceOptions);
  bishengir::compat::populateHFusionReductionPatterns(patterns, deviceOptions);
}

void mlir::populateMatmulPatternsAndLegality(
    RewritePatternSet &patterns, ConversionTarget &target,
    const ConvertHFusionToHIVMOptions &options, bool isRegBasedArch) {
  bishengir::DeviceMappingOptions deviceOptions =
      toDeviceMappingOptions(options, isRegBasedArch);
  target.addIllegalOp<linalg::MatmulOp, linalg::BatchMatmulOp,
                      linalg::MatmulTransposeAOp, linalg::MatmulTransposeBOp>();
  bishengir::to_hivm::populateLinalgMatmulPatterns(patterns, deviceOptions);
  bishengir::compat::populateHFusionMatmulPatternsAndLegality(patterns, target,
                                                              deviceOptions);
}

std::unique_ptr<Pass> mlir::createHFusionToHIVMConversionPass() {
  return std::make_unique<ConvertHFusionToHIVMPass>();
}

std::unique_ptr<Pass> mlir::createHFusionToHIVMConversionPass(
    const ConvertHFusionToHIVMOptions &option) {
  return std::make_unique<ConvertHFusionToHIVMPass>(option);
}
