//===- HIVMV2Pipelines.cpp - HIVM v2 pipeline ---------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The v2 pipeline keeps the MIX unsplit through bufferization, the memory
// plans and the cross-core solve; the split is the last structural pass.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Transforms/Device/DataMovement.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

using namespace mlir;
using namespace mlir::hivm;

void bishengir::device::addRegBaseDataMovement(OpPassManager &pm,
                                               llvm::StringRef target) {
  // Reuse the existing CV movement pass; TCB insertion owns UB -> L1.
  pm.nest<func::FuncOp>().addPass(createInsertCVTightCoupledBufferPass());
  InsertLoadStoreForMixCVOptions cvOptions;
  cvOptions.enableLegacy = false;
  cvOptions.target = target.str();
  pm.nest<func::FuncOp>().addPass(createInsertLoadStoreForMixCVPass(cvOptions));

  pm.nest<func::FuncOp>().addPass(createMarkTightlyCoupledBufferPass());
  pm.nest<func::FuncOp>().addPass(createHoistTightlyCoupledAllocPass());

  // TCB ids must exist on the MIX before the split.
  pm.addPass(createCacheModuleTargetPass());
  pm.addPass(createInsertFixpipePass());
  pm.addPass(createInlineFixpipePass());
}

void bishengir::device::addRegBaseLayoutConversions(OpPassManager &pm) {
  pm.nest<func::FuncOp>().addPass(createInsertConvertLayoutPass());
  PropagateConvertLayoutOptions propagateOptions;
  propagateOptions.allowAgnosticOps = false;
  pm.nest<func::FuncOp>().addPass(
      createPropagateConvertLayoutPass(propagateOptions));
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());
  pm.nest<func::FuncOp>().addPass(createCombineOptimizedConvertLayoutPass());
  pm.nest<func::FuncOp>().addPass(createConvertLayoutToTransposePass());
}
