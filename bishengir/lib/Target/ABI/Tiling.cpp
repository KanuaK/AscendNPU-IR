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

#include "bishengir/Conversion/ArithToAffine/ArithToAffine.h"
#include "bishengir/Dialect/HFusion/Transforms/Passes.h"
#include "bishengir/Target/ABI/Workspace.h"
#include "bishengir/Transforms/Tensor/KernelTransforms.h"
#include "mlir/Dialect/SCF/Transforms/Passes.h"
#include "mlir/Pass/PassManager.h"

using namespace mlir;
using namespace mlir::hfusion;

void bishengir::abi::addTilingDataPacking(OpPassManager &pm,
                                          bool enableMultiKernel) {
  pm.addPass(createConstantizeTilingDataPass());
  bishengir::tensor::addGraphCanonicalization(
      pm, bishengir::tensor::GraphPhase::AfterTiling);
  PackTilingDataOptions packOptions;
  packOptions.emitGetTilingStructSizeFunction = !enableMultiKernel;
  packOptions.packTilingKey = false;
  pm.addPass(createPackTilingDataPass(packOptions));
  // after tiling is all constantized and packed, try to simplify loops
  pm.addPass(createArithToAffineConversionPass());
  bishengir::tensor::addGraphCanonicalization(
      pm, bishengir::tensor::GraphPhase::AfterTiling);
  pm.addPass(createSCFForLoopCanonicalizationPass());
  bishengir::tensor::addGraphCanonicalization(
      pm, bishengir::tensor::GraphPhase::AfterTiling);
}
