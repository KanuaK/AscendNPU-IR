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

#include "bishengir/Dialect/Tensor/Transforms/Passes.h"
#include "bishengir/Transforms/Passes.h"
#include "bishengir/Transforms/Tensor/KernelTransforms.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

using namespace mlir;

void bishengir::tensor::addGraphCanonicalization(OpPassManager &pm,
                                                 GraphPhase phase,
                                                 bool preserveAlignedSlices) {
  CanonicalizerOptions options;
  if (phase == GraphPhase::BeforeTiling)
    options.disabledPatterns = {
        "(anonymous "
        "namespace)::FoldFillWithTensorReshape<mlir::tensor::CollapseShapeOp>",
        "(anonymous "
        "namespace)::FoldFillWithTensorReshape<mlir::tensor::ExpandShapeOp>"};
  else if (phase == GraphPhase::AfterTiling)
    options.disabledPatterns = {"FoldTransposeWithTranspose"};
  pm.addPass(createCSEPass());
  pm.addPass(bishengir::createExtendedCanonicalizerPass(options));
  pm.nest<func::FuncOp>().addPass(
      mlir::tensor::createNormalizeTensorOpsPass(preserveAlignedSlices));
}
