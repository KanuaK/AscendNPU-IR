//===- Synchronization.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Transforms/Sync/Synchronization.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/PassManager.h"

using namespace mlir;
using namespace mlir::hivm;

void bishengir::sync::addIntraCoreSynchronization(
    OpPassManager &pm, const IntraCoreOptions &options) {
  switch (options.mode) {
  case IntraCoreMode::Explicit:
    return;
  case IntraCoreMode::Graph: {
    GraphSyncSolverOptions graph;
    graph.enableUnitFlag = options.useUnitFlags;
    graph.solverVersion = options.solverVersion;
    pm.nest<func::FuncOp>().addPass(createGraphSyncSolverPass(graph));
    return;
  }
  case IntraCoreMode::Legacy:
  case IntraCoreMode::BarrierAll: {
    InjectSyncOptions inject;
    inject.enableUnitFlag = options.useUnitFlags;
    inject.assumeAliveLoops = options.assumeAliveLoops;
    if (options.mode == IntraCoreMode::BarrierAll)
      inject.syncMode = SyncMode::BARRIERALL;
    pm.nest<func::FuncOp>().addPass(createInjectSyncPass(inject));
    return;
  }
  }
}

void bishengir::sync::addCrossCoreSynchronization(
    OpPassManager &pm, const CrossCoreOptions &options) {
  if (options.mode == CrossCoreMode::Graph &&
      options.disableAutoInjectBlockSync)
    return;

  MarkRealCoreTypeOptions mark;
  mark.enablePreload = options.preload;
  mark.workspaceMultiBufferNum = options.workspaceMultiBufferCount;
  pm.addPass(createMarkRealCoreTypePass(mark));

  if (options.mode == CrossCoreMode::Graph) {
    CrossCoreGSSOptions graph;
    graph.forceIsRegBased = options.forceRegisterBased;
    graph.blockAllSync = options.blockAll;
    graph.solverVersion = options.solverVersion;
    pm.nest<func::FuncOp>().addPass(createCrossCoreGSSPass(graph));
  } else {
    InjectBlockSyncOptions inject;
    inject.blockAllSync = options.blockAll;
    inject.assumeAliveLoops = options.assumeAliveLoops;
    inject.disableAutoInjectBlockSync = options.disableAutoInjectBlockSync;
    pm.nest<func::FuncOp>().addPass(createInjectBlockSyncPass(inject));
  }

  mark.removeCoreTypeAttrs = true;
  pm.addPass(createMarkRealCoreTypePass(mark));
}
