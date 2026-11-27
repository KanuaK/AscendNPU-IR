//===- HFusionPipelines.cpp - HFusion pipelines -----------------*- C++ -*-===//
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

#include "bishengir/Transforms/Tensor/KernelTransforms.h"
#include "bishengir/Conversion/ArithToAffine/ArithToAffine.h"
#include "bishengir/Dialect/HFusion/Transforms/Passes.h"
#include "bishengir/Target/ABI/Tiling.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/Transforms/Passes.h"
#include "mlir/Pass/PassManager.h"

using namespace mlir;
using namespace mlir::hfusion;

void bishengir::tensor::addKernelFormation(OpPassManager &pm,
                                           const KernelFusionOptions &options) {
  pm.nest<func::FuncOp>().addPass(createFoldSymbolicDimPass());
  pm.nest<func::FuncOp>().addPass(createInferFuncFusionKind());
  HFusionOpFusionOptions opFusionPassOption;
  opFusionPassOption.alwaysInline = false;
  opFusionPassOption.moveOutToParam = false;
  opFusionPassOption.outputMode = OutputMode::Multiple;
  opFusionPassOption.maxHorizontalFusionSize = options.maxHorizontalFusionSize;
  opFusionPassOption.enableMultiKernel = options.enableMultiKernel;
  pm.addPass(createHFusionOpFusionPass(opFusionPassOption));
  bishengir::tensor::addGraphCanonicalization(
      pm, bishengir::tensor::GraphPhase::BeforeTiling);
  OutlineSingleOpOptions OutlineSingleOpOptions;
  OutlineSingleOpOptions.moveOutToParam = false;
  pm.nest<func::FuncOp>().addPass(
      createOutlineSingleOpPass(OutlineSingleOpOptions));
  bishengir::tensor::addGraphCanonicalization(
      pm, bishengir::tensor::GraphPhase::BeforeTiling);
  pm.nest<func::FuncOp>().addPass(createUnfoldSymbolicDimPass());
  pm.nest<func::FuncOp>().addPass(createDropSymbolsPass());
  pm.addPass(createEliminateDuplicateFuncsPass());
}

void bishengir::tensor::addGraphTiling(OpPassManager &pm,
                                       const GraphTilingOptions &options) {
  if (options.enableOpsReorder)
    pm.nest<func::FuncOp>().addPass(createReorderOpsByBFS());
  bishengir::tensor::addGraphCanonicalization(
      pm, bishengir::tensor::GraphPhase::BeforeTiling);
  // Decompose tranpose ops before auto-schedule
  DecomposeOptions decomposeOptions;
  decomposeOptions.hfusionDecomposePhase =
      bishengir::DecomposePhase::AFTER_HFUSION_FLATTEN;
  pm.nest<func::FuncOp>().addPass(createDecomposePass(decomposeOptions));
  AutoScheduleOptions autoScheduleOptions;
  autoScheduleOptions.blockDim = options.blockDim;
  autoScheduleOptions.enableAutoMultiBuffer = options.enableAutoMultiBuffer;
  autoScheduleOptions.enableDeterministicComputing =
      options.enableDeterministicComputing;
  autoScheduleOptions.maxBufferCntTuning = options.maxBufferCountTuning;
  autoScheduleOptions.cubeTilingTuning = options.cubeTilingTuning;
  autoScheduleOptions.enableCountBufferDmaOpt = options.enableCountBufferDmaOpt;
  autoScheduleOptions.externalTilingFuncPath = options.externalTilingFuncPath;
  autoScheduleOptions.enableManageHostResources =
      options.enableManageHostResources;
  autoScheduleOptions.enableSymbolAnalysis = options.enableSymbolAnalysis;
  pm.addPass(createHFusionAutoSchedulePass(autoScheduleOptions));
  pm.nest<func::FuncOp>().addPass(createDecomposeMulti());
  // Auto Schedule might generated generic ops.
  pm.nest<func::FuncOp>().addPass(createConvertGenericToNamedOpPass());
  if (options.enableOpsReorder) {
    bishengir::tensor::addGraphCanonicalization(
        pm, bishengir::tensor::GraphPhase::AfterTiling);
    pm.nest<func::FuncOp>().addPass(createReorderOpsByBFS());
  }
  pm.addPass(bishengir::abi::createConstantizeTilingDataPass());
  bishengir::tensor::addGraphCanonicalization(
      pm, bishengir::tensor::GraphPhase::AfterTiling);
  bishengir::abi::PackTilingDataOptions packOptions;
  packOptions.emitGetTilingStructSizeFunction = !options.enableMultiKernel;
  packOptions.packTilingKey = false;
  pm.addPass(bishengir::abi::createPackTilingDataPass(packOptions));
  // Packing changes return values and loop bounds. Clean up the graph before
  // outlining the Host entry.
  pm.addPass(createArithToAffineConversionPass());
  bishengir::tensor::addGraphCanonicalization(
      pm, bishengir::tensor::GraphPhase::AfterTiling);
  pm.addPass(createSCFForLoopCanonicalizationPass());
  bishengir::tensor::addGraphCanonicalization(
      pm, bishengir::tensor::GraphPhase::AfterTiling);
  if (!options.enableMultiKernel) {
    WrapHostFuncOptions wrapOptions{/*removeUnusedArguments=*/true};
    pm.addPass(createWrapHostFuncPass(wrapOptions));
  }
}
