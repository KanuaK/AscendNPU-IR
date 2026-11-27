//===- CompileInvocationTest.cpp
//------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Compiler/ModuleResult.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectResourceBlobManager.h"
#include "gtest/gtest.h"
#include <iterator>

using namespace mlir;
using namespace bishengir::compiler;

namespace {
TEST(CompileInvocation, PublishesResourcesWithTheirRequestedAlignment) {
  MLIRContext parent;
  Builder builder(&parent);
  OwningOpRef<ModuleOp> module = ModuleOp::create(builder.getUnknownLoc());
  constexpr int32_t storage[] = {11, 0, -9, 23};
  llvm::ArrayRef<int32_t> values(storage);
  auto blob = HeapAsmResourceBlob::allocateAndCopyWithAlign(
      llvm::ArrayRef<char>(reinterpret_cast<const char *>(values.data()),
                           values.size() * sizeof(int32_t)),
      128);
  auto type = RankedTensorType::get({4}, builder.getI32Type());
  (*module)->setAttr("test.data", DenseI32ResourceElementsAttr::get(
                                      type, "weights", std::move(blob)));

  auto compile =
      [&](OwningOpRef<ModuleOp> input) -> FailureOr<OwningOpRef<ModuleOp>> {
    EXPECT_NE(input->getContext(), &parent);
    auto data =
        (*input)->getAttrOfType<DenseI32ResourceElementsAttr>("test.data");
    if (!data || !data.tryGetAsArrayRef() || *data.tryGetAsArrayRef() != values)
      return failure();
    (*input)->setAttr("test.done", UnitAttr::get(input->getContext()));
    return std::move(input);
  };
  ASSERT_TRUE(succeeded(runIsolatedCompile(*module, compile)));
  EXPECT_TRUE((*module)->hasAttr("test.done"));
  auto data =
      (*module)->getAttrOfType<DenseI32ResourceElementsAttr>("test.data");
  ASSERT_TRUE(data);
  ASSERT_TRUE(data.tryGetAsArrayRef());
  EXPECT_EQ(*data.tryGetAsArrayRef(), values);
  EXPECT_EQ(data.getRawHandle().getBlob()->getDataAlignment(), 128u);
}

TEST(CompileInvocation, ForwardsDiagnosticTreeAndRetainsInputOnFailure) {
  MLIRContext parent;
  OwningOpRef<ModuleOp> module = ModuleOp::create(UnknownLoc::get(&parent));
  int count = 0;
  ScopedDiagnosticHandler handler(&parent, [&](Diagnostic &diag) {
    ++count;
    EXPECT_EQ(diag.getSeverity(), DiagnosticSeverity::Error);
    EXPECT_EQ(diag.str(), "invalid layout");
    EXPECT_EQ(diag.getLocation(),
              FileLineColLoc::get(&parent, "kernel.tt", 7, 2));
    ASSERT_EQ(std::distance(diag.getNotes().begin(), diag.getNotes().end()), 1);
    const Diagnostic &note = *diag.getNotes().begin();
    EXPECT_EQ(note.str(), "layout declared here");
    EXPECT_EQ(note.getLocation(),
              NameLoc::get(StringAttr::get(&parent, "tile"),
                           FileLineColLoc::get(&parent, "kernel.tt", 3, 4)));
  });
  auto compile =
      [](OwningOpRef<ModuleOp> input) -> FailureOr<OwningOpRef<ModuleOp>> {
    MLIRContext *ctx = input->getContext();
    (*input)->setAttr("test.partial", UnitAttr::get(ctx));
    auto diag = emitError(FileLineColLoc::get(ctx, "kernel.tt", 7, 2),
                          "invalid layout");
    diag.attachNote(NameLoc::get(StringAttr::get(ctx, "tile"),
                                 FileLineColLoc::get(ctx, "kernel.tt", 3, 4)))
        << "layout declared here";
    return failure();
  };
  EXPECT_TRUE(failed(runIsolatedCompile(*module, compile)));
  EXPECT_EQ(count, 1);
  EXPECT_FALSE((*module)->hasAttr("test.partial"));
}
} // namespace
