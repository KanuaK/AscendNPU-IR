//===- StageBuildersTest.cpp
//------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HFusion/Transforms/AutoSchedule/ShallowCVSchedule.h"
#include "bishengir/Transforms/Bufferization/Bufferization.h"
#include "bishengir/Transforms/Device/DataMovement.h"
#include "bishengir/Transforms/Sync/Synchronization.h"
#include "bishengir/Transforms/Tensor/KernelTransforms.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/Support/raw_ostream.h"
#include "gtest/gtest.h"

namespace {
using mlir::OpPassManager;
using namespace bishengir::sync;

std::string pipeline(const OpPassManager &pm) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  pm.printAsTextualPipeline(stream);
  return text;
}

void expectInOrder(const std::string &text,
                   std::initializer_list<const char *> names) {
  size_t next = 0;
  for (llvm::StringRef name : names) {
    auto pos = text.find(name.str(), next);
    ASSERT_NE(pos, std::string::npos) << name.str() << " in " << text;
    next = pos + name.size();
  }
}

TEST(Synchronization, ExplicitAndLegacyHaveDifferentRoles) {
  OpPassManager pm("builtin.module", OpPassManager::Nesting::Implicit);
  IntraCoreOptions intra;
  intra.mode = IntraCoreMode::Explicit;
  addIntraCoreSynchronization(pm, intra);
  EXPECT_TRUE(pm.empty());

  CrossCoreOptions cross;
  cross.mode = CrossCoreMode::Legacy;
  cross.disableAutoInjectBlockSync = true;
  addCrossCoreSynchronization(pm, cross);
  expectInOrder(pipeline(pm),
                {"hivm-mark-real-core-type", "hivm-inject-block-sync",
                 "disable-auto-inject-block-sync=true",
                 "hivm-mark-real-core-type"});
}

TEST(Synchronization, DisabledRegBaseSkipsEndpointMarks) {
  OpPassManager pm("builtin.module", OpPassManager::Nesting::Implicit);
  CrossCoreOptions options;
  options.forceRegisterBased = true;
  options.disableAutoInjectBlockSync = true;
  addCrossCoreSynchronization(pm, options);
  EXPECT_TRUE(pm.empty());
}

TEST(Synchronization, BarrierReplacesIntraCoreGraphSolver) {
  OpPassManager pm("builtin.module", OpPassManager::Nesting::Implicit);
  IntraCoreOptions options;
  options.mode = IntraCoreMode::BarrierAll;
  options.useUnitFlags = true;
  addIntraCoreSynchronization(pm, options);
  auto text = pipeline(pm);
  expectInOrder(text, {"hivm-inject-sync", "enable-unit-flag=true"});
  EXPECT_EQ(text.find("hivm-graph-sync-solver"), std::string::npos);
}

TEST(DeviceMovement, CoupledExchangePrecedesFixpipe) {
  OpPassManager pm("builtin.module", OpPassManager::Nesting::Implicit);
  bishengir::device::addRegBaseDataMovement(pm, "Ascend950PR_9579");
  expectInOrder(pipeline(pm), {"hivm-insert-cv-tight-coupled-buffer",
                               "hivm-insert-load-store-for-mix-cv",
                               "hivm-mark-tightly-coupled-buffer",
                               "hivm-hoist-tightly-coupled-alloc",
                               "hivm-insert-fixpipe", "hivm-inline-fixpipe"});
}

TEST(DeviceMovement, LayoutCanRunWithoutExchangeConstruction) {
  OpPassManager pm("builtin.module", OpPassManager::Nesting::Implicit);
  bishengir::device::addRegBaseLayoutConversions(pm);
  auto text = pipeline(pm);
  expectInOrder(text,
                {"hivm-insert-convert-layout", "hivm-propagate-convert-layout",
                 "hivm-combine-optimized-convert-layout",
                 "hivm-convert-layout-to-transpose"});
  EXPECT_EQ(text.find("hivm-insert-fixpipe"), std::string::npos);
}

TEST(Bufferization, LoopCopiesPrecedeVectorFunctionInlining) {
  for (bool regBase : {false, true}) {
    OpPassManager pm("builtin.module", OpPassManager::Nesting::Implicit);
    bishengir::bufferization::addDeviceBufferization(pm, regBase);
    auto text = pipeline(pm);
    expectInOrder(text, {"normalize-to-tensor", "insert-loop-init-copies",
                         "tensor-copy-insertion", "tensor-copy-insertion",
                         "bufferize-module-op"});
    if (regBase)
      expectInOrder(text, {"tensor-copy-insertion", "inline-func-to-scope",
                           "bufferize-module-op", "outline-scope"});
    else
      EXPECT_EQ(text.find("inline-func-to-scope"), std::string::npos);
  }
}

TEST(Bufferization, VectorFunctionMergeUsesTheSelectedRepresentation) {
  using bishengir::bufferization::getVFMergePhase;
  using bishengir::bufferization::VFMergePhase;
  EXPECT_EQ(getVFMergePhase(0), VFMergePhase::Disabled);
  EXPECT_EQ(getVFMergePhase(-1), VFMergePhase::Disabled);
  EXPECT_EQ(getVFMergePhase(3), VFMergePhase::Disabled);
  EXPECT_EQ(getVFMergePhase(1), VFMergePhase::BeforeBufferization);
  EXPECT_EQ(getVFMergePhase(2), VFMergePhase::AfterBufferization);
  for (auto phase : {VFMergePhase::Disabled, VFMergePhase::BeforeBufferization,
                     VFMergePhase::AfterBufferization}) {
    OpPassManager pm("builtin.module", OpPassManager::Nesting::Implicit);
    bishengir::bufferization::addRegBaseBufferization(pm, phase);
    auto text = pipeline(pm);
    EXPECT_EQ(text.find("hivm-merge-vf"), text.rfind("hivm-merge-vf"));
    if (phase == VFMergePhase::Disabled)
      EXPECT_EQ(text.find("hivm-merge-vf"), std::string::npos);
    else if (phase == VFMergePhase::BeforeBufferization)
      expectInOrder(text, {"hivm-merge-vf", "hivm-simplify-vf-args",
                           "bufferize-module-op"});
    else
      expectInOrder(text, {"hivm-simplify-vf-args", "bufferize-module-op",
                           "hivm-merge-vf"});
  }
}

TEST(GraphTiling, SchedulersKeepTheirOwnBlockCounts) {
  mlir::MLIRContext context;
  context.loadDialect<mlir::func::FuncDialect>();
  mlir::OpBuilder builder(&context);
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::ModuleOp::create(builder.getUnknownLoc());
  builder.setInsertionPointToStart(module->getBody());
  auto func = builder.create<mlir::func::FuncOp>(
      builder.getUnknownLoc(), "kernel", builder.getFunctionType({}, {}));
  mlir::AutoScheduleOptions options;
  options.blockDim = 40;
  mlir::hfusion::ShallowCVScheduler first(func, options);
  options.blockDim = 20;
  mlir::hfusion::ShallowCVScheduler second(func, options);
  EXPECT_EQ(first.getAutoScheduleOptions().blockDim, 40u);
  EXPECT_EQ(second.getAutoScheduleOptions().blockDim, 20u);
}

TEST(GraphTiling, KernelFormationPassesRespectFusionLimit) {
  OpPassManager formation("builtin.module", OpPassManager::Nesting::Implicit);
  bishengir::tensor::addKernelFormation(formation, {3, true});
  expectInOrder(pipeline(formation),
                {"hfusion-fuse-ops", "max-horizontal-fusion-size=3",
                 "hfusion-outline-single-op"});
}

TEST(GraphTiling, PackingFollowsSchedulingAndPrecedesHostWrapping) {
  for (bool multi : {false, true}) {
    OpPassManager pm("builtin.module", OpPassManager::Nesting::Implicit);
    bishengir::tensor::GraphTilingOptions options;
    options.enableMultiKernel = multi;
    bishengir::tensor::addGraphTiling(pm, options);
    expectInOrder(pipeline(pm),
                  {"hfusion-auto-schedule", "hfusion-constantize-tiling-data",
                   "hfusion-pack-tiling-data",
                   multi ? "emit-get-tiling-struct-size-function=false"
                         : "emit-get-tiling-struct-size-function=true"});
    auto text = pipeline(pm);
    if (multi)
      EXPECT_EQ(text.find("hfusion-wrap-host-func"), std::string::npos);
    else
      expectInOrder(text,
                    {"hfusion-pack-tiling-data", "hfusion-wrap-host-func"});
  }
}
} // namespace
