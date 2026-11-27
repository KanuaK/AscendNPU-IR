//===- RetryTest.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Compiler/ModuleResult.h"
#include "bishengir/Compiler/Retry/RetriablePassManager.h"
#include "bishengir/Compiler/Retry/UbOverflowRetryPolicy.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/STLExtras.h"
#include "gtest/gtest.h"
#include <string>
#include <vector>

using namespace mlir;
using namespace bishengir;

namespace {
class RecordAttempt
    : public PassWrapper<RecordAttempt, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RecordAttempt)

  explicit RecordAttempt(StringRef error) : error(error.str()) {}
  void runOnOperation() override {
    ModuleOp mod = getOperation();
    if (!error.empty()) {
      mod->setAttr("test.partial", UnitAttr::get(&getContext()));
      mod.emitError(error);
      return signalPassFailure();
    }
    if (mod->hasAttr("test.partial")) {
      mod.emitError("retry received a partially transformed module");
      return signalPassFailure();
    }
    mod.emitWarning("using fallback layout");
    mod->setAttr("test.complete", UnitAttr::get(&getContext()));
  }

private:
  std::string error;
};

class LeaveEmptyBlock
    : public PassWrapper<LeaveEmptyBlock, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LeaveEmptyBlock)

  void runOnOperation() override {
    auto mod = getOperation();
    OpBuilder builder(mod.getBodyRegion());
    auto func = builder.create<func::FuncOp>(mod.getLoc(), "unfinished",
                                             builder.getFunctionType({}, {}));
    func.addEntryBlock();
  }
};

struct CompilerRetryTest : testing::Test {
  MLIRContext context;
  BiShengIRCompileMainConfig config;
  ModuleOp module = ModuleOp::create(UnknownLoc::get(&context));
  std::vector<std::unique_ptr<Diagnostic>> diagnostics;
  std::vector<AppliedCompileFallback> fallbacks;
  ScopedDiagnosticHandler handler{
      &context, [&](Diagnostic &diag) {
        diagnostics.push_back(std::make_unique<Diagnostic>(std::move(diag)));
      }};

  CompilerRetryTest() {
    context.loadDialect<func::FuncDialect>();
    config.setEnableCodeMotion(false);
    config.setEnableAutoMultiBuffer(true);
    config.setVerifyEach(false);
  }
  ~CompilerRetryTest() override { module.erase(); }
};

TEST_F(CompilerRetryTest,
       PublishingAnEmbeddedModuleKeepsItsParentAndReplacesItsBody) {
  OpBuilder builder(&context);
  auto loc = module.getLoc();
  auto original = ModuleOp::create(loc, StringRef("kernel_module"));
  module.getBody()->push_back(original);
  original->setAttr("test.old", builder.getUnitAttr());
  auto resultLoc = NameLoc::get(builder.getStringAttr("winner"));
  OwningOpRef<ModuleOp> result(
      ModuleOp::create(resultLoc, StringRef("kernel_module")));
  result->getOperation()->setAttr("test.new", builder.getUnitAttr());
  builder.setInsertionPointToStart(result->getBody());
  auto kernel = builder.create<func::FuncOp>(resultLoc, "generated",
                                             builder.getFunctionType({}, {}));
  kernel.setPrivate();

  ASSERT_TRUE(
      succeeded(compiler::adoptModuleResult(original, std::move(result))));

  EXPECT_EQ(original->getParentOp(), module.getOperation());
  EXPECT_EQ(original.getLoc(), resultLoc);
  EXPECT_EQ(module.lookupSymbol<ModuleOp>("kernel_module"), original);
  EXPECT_FALSE(original->hasAttr("test.old"));
  EXPECT_TRUE(original->hasAttr("test.new"));
  EXPECT_EQ(original.lookupSymbol<func::FuncOp>("generated"), kernel);
}

TEST_F(CompilerRetryTest, PublishingCannotRenameOrHideAnEmbeddedSymbol) {
  auto loc = module.getLoc();
  auto original = ModuleOp::create(loc, StringRef("existing"));
  auto sibling = ModuleOp::create(loc, StringRef("occupied"));
  module.getBody()->push_back(original);
  module.getBody()->push_back(sibling);
  OwningOpRef<ModuleOp> renamed(ModuleOp::create(loc, StringRef("occupied")));
  EXPECT_TRUE(
      failed(compiler::adoptModuleResult(original, std::move(renamed))));
  OwningOpRef<ModuleOp> hidden(original.clone());
  SymbolTable::setSymbolVisibility(*hidden, SymbolTable::Visibility::Private);
  EXPECT_TRUE(failed(compiler::adoptModuleResult(original, std::move(hidden))));
  EXPECT_EQ(module.lookupSymbol<ModuleOp>("existing"), original);
  EXPECT_EQ(module.lookupSymbol<ModuleOp>("occupied"), sibling);
  EXPECT_FALSE(original.getSymVisibilityAttr());
}

TEST_F(CompilerRetryTest, InvalidInputIsRejectedBeforeEvenAnEmptyPipeline) {
  OpBuilder builder(module.getBodyRegion());
  auto invalid = builder.create<func::FuncOp>(module.getLoc(), "invalid",
                                              builder.getFunctionType({}, {}));
  invalid.addEntryBlock();
  RetriablePassManager manager(config, &context);
  for (bool each : {false, true}) {
    config.setVerifyEach(each);
    bool entered = false;
    auto empty = [&](PassManager &) { entered = true; };
    EXPECT_TRUE(failed(manager.runOnce(module, empty, "device")));
    EXPECT_FALSE(entered);
  }
}

TEST_F(CompilerRetryTest, SuccessfulRetryPublishesOnlyItsOwnIR) {
  RetriablePassManager manager(config, &context);
  manager.addPolicy(std::make_unique<UbOverflowRetryPolicy>());
  Operation *original = module.getOperation();
  unsigned attempts = 0;
  module.emitWarning("earlier stage");
  auto pipeline = [&](PassManager &pm) {
    ++attempts;
    pm.addPass(std::make_unique<RecordAttempt>(
        config.getEnableAutoMultiBuffer() ? "UB overflow" : ""));
  };
  ASSERT_TRUE(succeeded(manager.runWithRetry(module, pipeline, "device",
                                             diagnostics, fallbacks)));
  EXPECT_EQ(attempts, 2u);
  EXPECT_EQ(module.getOperation(), original);
  EXPECT_FALSE(module->hasAttr("test.partial"));
  EXPECT_TRUE(module->hasAttr("test.complete"));
  ASSERT_EQ(diagnostics.size(), 2u);
  EXPECT_EQ(diagnostics.front()->str(), "earlier stage");
  EXPECT_EQ(diagnostics.back()->str(), "using fallback layout");
  ASSERT_EQ(fallbacks.size(), 1u);
  EXPECT_EQ(fallbacks.front().retryOption, "enable-auto-multi-buffer");
}

TEST_F(CompilerRetryTest, EarlierOverflowCannotRetryAnUnrelatedFailure) {
  RetriablePassManager manager(config, &context);
  manager.addPolicy(std::make_unique<UbOverflowRetryPolicy>());
  module.emitWarning("UB overflow in another stage");
  unsigned attempts = 0;
  auto pipeline = [&](PassManager &pm) {
    ++attempts;
    pm.addPass(std::make_unique<RecordAttempt>("invalid device mapping"));
  };
  EXPECT_TRUE(failed(manager.runWithRetry(module, pipeline, "device",
                                          diagnostics, fallbacks)));
  EXPECT_EQ(attempts, 1u);
  EXPECT_FALSE(module->hasAttr("test.partial"));
  EXPECT_TRUE(config.getEnableAutoMultiBuffer());
  EXPECT_TRUE(fallbacks.empty());
  EXPECT_TRUE(llvm::any_of(diagnostics, [](const auto &diag) {
    return diag->str() == "invalid device mapping";
  }));
}

TEST_F(CompilerRetryTest, FinalVerificationRejectsAnInvalidResult) {
  RetriablePassManager manager(config, &context);
  auto pipeline = [](PassManager &pm) {
    pm.addPass(std::make_unique<LeaveEmptyBlock>());
  };
  EXPECT_TRUE(failed(manager.runWithRetry(module, pipeline, "device",
                                          diagnostics, fallbacks)));
  EXPECT_TRUE(module.getOps<func::FuncOp>().empty());
  EXPECT_TRUE(llvm::any_of(diagnostics, [](const auto &diag) {
    return StringRef(diag->str()).contains("Verification failed after device");
  }));
}
} // namespace
