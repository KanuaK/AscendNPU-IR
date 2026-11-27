//===- HIVMBufferizationPipeline.cpp - HIVM bufferization pipeline --------===//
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

#include "bishengir/Dialect/HIVM/Pipelines/HIVMBufferizationPipeline.h"
#include "bishengir/Transforms/Bufferization/Bufferization.h"
#include "bishengir/Transforms/Vector/VectorFunction.h"

#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/Tensor/Transforms/Passes.h"

#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

using namespace mlir::bufferization;

namespace mlir {
namespace hivm {

void bufferizationPipelineBase(OpPassManager &pm, bool isRegBased) {
  bishengir::bufferization::addDeviceBufferization(pm, isRegBased);
}

void bufferizationPipeline(OpPassManager &pm,
                           const HIVMPipelineOptions &hivmPipelineOptions) {
  const bool isRegBased =
      hacc::utils::isRegBasedArch(hivmPipelineOptions.target);
  if (hivmPipelineOptions.enableTritonKernelCompile) {
    pm.nest<func::FuncOp>().addPass(
        tensor::createOptimizeDpsOpWithYieldedInsertSlicePass());
  }
  if (isRegBased ? hivmPipelineOptions.enableTritonKernelCompile
                 : hivmPipelineOptions.enableUbufSaving) {
    pm.nest<func::FuncOp>().addPass(createSinkOpToConsumerInLoopPass());
  }
  if (isRegBased) {
    if (hivmPipelineOptions.enableVfMergeLevel == 1) {
      pm.addPass(bishengir::vector::createMergeVectorFunctionsPass(
          {1, 4, nullptr, bishengir::vector::SymbolScope::ClosedDeviceModule}));
    }
    pm.addPass(bishengir::vector::createSimplifyVectorFunctionArgumentsPass(
        bishengir::vector::SymbolScope::ClosedDeviceModule));
  }
  bishengir::bufferization::addDeviceBufferization(pm, isRegBased);
  if (isRegBased && hivmPipelineOptions.enableVfMergeLevel == 2) {
    pm.addPass(bishengir::vector::createMergeVectorFunctionsPass(
        {2, 4, nullptr, bishengir::vector::SymbolScope::ClosedDeviceModule}));
  }
  canonicalizationHIVMPipeline(pm);
  pm.addPass(bufferization::createDropEquivalentBufferResultsPass());
  pm.addPass(createConvertToHIVMOpPass());
  canonicalizationHIVMPipeline(pm);
  pm.addPass(createDropEquivalentBufferResultsPass());
}

} // namespace hivm
} // namespace mlir
