//===- ProtonScopesTest.cpp
//------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Extensions/Instrumentation/ProtonScopes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Parser/Parser.h"
#include "gtest/gtest.h"

using namespace mlir;
using namespace bishengir::instrumentation;

namespace {
struct ProtonScopesTest : testing::Test {
  MLIRContext context;
  ProtonScopesTest() {
    context.loadDialect<func::FuncDialect, scf::SCFDialect,
                        mlir::triton::proton::ProtonDialect>();
  }
};

TEST_F(ProtonScopesTest, IndependentFunctionsAndBranchesShareModuleNumbering) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @first(%cond : i1) {
        proton.record start "outer"
        scf.if %cond {
          proton.record start "tile"
          proton.record end "tile"
        } else {
          proton.record start "tile"
          proton.record end "tile"
        }
        proton.record end "outer"
        return
      }
      func.func @second() {
        proton.record start "outer"
        proton.record end "outer"
        return
      }
    })mlir",
                                            &context);
  ASSERT_TRUE(module);
  auto plan = analyzeProtonScopes(*module);
  ASSERT_TRUE(succeeded(plan));
  ASSERT_EQ(plan->scopes.size(), 4u);
  EXPECT_EQ(plan->scopes[0].name, "outer");
  EXPECT_EQ(plan->scopes[0].parentId, -1);
  EXPECT_EQ(plan->scopes[1].name, "tile");
  EXPECT_EQ(plan->scopes[1].parentId, 0);
  EXPECT_EQ(plan->scopes[2].name, "tile");
  EXPECT_EQ(plan->scopes[2].parentId, 0);
  EXPECT_EQ(plan->scopes[3].parentId, -1);
  const unsigned expected[] = {0, 1, 1, 2, 2, 0, 3, 3};
  ASSERT_EQ(plan->boundaries.size(), 8u);
  for (unsigned i = 0; i < 8; ++i) {
    auto boundary = plan->boundaries[i];
    EXPECT_EQ(boundary.scopeIndex, expected[i]);
    EXPECT_EQ(boundary.record.getName(), plan->scopes[expected[i]].name);
  }
}

TEST_F(ProtonScopesTest,
       ClosingAnInheritedScopeReportsTheRecordAndPreservesIR) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @invalid(%cond : i1) {
        proton.record start "outer"
        scf.if %cond {
          proton.record end "outer"
        }
        return
      }
    })mlir",
                                            &context);
  ASSERT_TRUE(module);
  std::string emitted;
  ScopedDiagnosticHandler handler(
      &context, [&](Diagnostic &diag) { emitted = diag.str(); });
  EXPECT_TRUE(failed(analyzeProtonScopes(*module)));
  EXPECT_NE(emitted.find("crosses a block or region boundary"),
            std::string::npos);
  unsigned records = 0;
  module->walk([&](mlir::triton::proton::RecordOp) { ++records; });
  EXPECT_EQ(records, 2u);
}

TEST_F(ProtonScopesTest, LastUsableScopePrecedesTheReservedDrainIds) {
  constexpr unsigned maxScopes = 392;
  const char *pair =
      "proton.record start \"sample\"\nproton.record end \"sample\"\n";
  std::string source = "module { func.func @sample() {\n";
  for (unsigned index = 0; index < maxScopes; ++index)
    source += pair;
  auto parse = [&] {
    return parseSourceString<ModuleOp>(source + "return } }", &context);
  };
  auto atLimit = parse();
  ASSERT_TRUE(atLimit);
  auto plan = analyzeProtonScopes(*atLimit);
  ASSERT_TRUE(succeeded(plan));
  EXPECT_EQ(plan->scopes.size(), maxScopes);
  EXPECT_EQ(plan->boundaries.back().scopeIndex, maxScopes - 1);

  source += pair;
  auto overLimit = parse();
  ASSERT_TRUE(overLimit);
  std::string emitted;
  ScopedDiagnosticHandler handler(
      &context, [&](Diagnostic &diag) { emitted = diag.str(); });
  EXPECT_TRUE(failed(analyzeProtonScopes(*overLimit)));
  EXPECT_NE(emitted.find("at most 392"), std::string::npos);
}

TEST_F(ProtonScopesTest, NoRecordsProduceAnEmptyPlan) {
  auto module = parseSourceString<ModuleOp>(
      "module { func.func private @external() }", &context);
  ASSERT_TRUE(module);
  auto plan = analyzeProtonScopes(*module);
  ASSERT_TRUE(succeeded(plan));
  EXPECT_TRUE(plan->scopes.empty());
  EXPECT_TRUE(plan->boundaries.empty());
}
} // namespace
