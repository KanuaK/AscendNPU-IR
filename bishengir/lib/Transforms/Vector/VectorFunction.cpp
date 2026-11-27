//===- VectorFunction.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Transforms/Vector/VectorFunction.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/Utils/RegbaseUtils.h"
#include "bishengir/Target/ABI/FunctionArguments.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/SmallPtrSet.h"

using namespace mlir;
using bishengir::vector::SymbolScope;

namespace {
class SimplifyVectorFunctionArgumentsPass final
    : public PassWrapper<SimplifyVectorFunctionArgumentsPass,
                         OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      SimplifyVectorFunctionArgumentsPass)
  SimplifyVectorFunctionArgumentsPass() = default;
  SimplifyVectorFunctionArgumentsPass(
      const SimplifyVectorFunctionArgumentsPass &other)
      : PassWrapper(other) {}
  explicit SimplifyVectorFunctionArgumentsPass(SymbolScope scope) {
    closed = scope == SymbolScope::ClosedDeviceModule;
  }
  StringRef getArgument() const final { return "hivm-simplify-vf-args"; }
  StringRef getDescription() const final {
    return "Remove unused arguments from direct-only vector functions";
  }
  void runOnOperation() final {
    auto scope =
        closed ? SymbolScope::ClosedDeviceModule : SymbolScope::PrivateOnly;
    if (failed(bishengir::vector::simplifyVectorFunctionArguments(
            getOperation(), scope)))
      signalPassFailure();
  }

private:
  Option<bool> closed{
      *this, "closed-device-module",
      llvm::cl::desc("Include public internal vector functions"),
      llvm::cl::init(false)};
};
} // namespace

llvm::LogicalResult
bishengir::vector::simplifyVectorFunctionArguments(ModuleOp module,
                                                   SymbolScope scope) {
  SmallVector<abi::ArgumentRemoval> edits;
  for (func::FuncOp function : module.getOps<func::FuncOp>()) {
    if (!hivm::isVF(function) || function.isExternal() ||
        hacc::utils::isCompilationRoot(function) ||
        function->hasAttr("global_kernel") ||
        (!function.isPrivate() &&
         (scope == SymbolScope::PrivateOnly || !function.isPublic())))
      continue;

    llvm::BitVector unused(function.getNumArguments());
    for (BlockArgument arg : function.getArguments())
      if (arg.use_empty())
        unused.set(arg.getArgNumber());
    if (unused.none())
      continue;
    auto edit = abi::planArgumentRemoval(function, std::move(unused));
    if (failed(edit))
      return failure();
    if (*edit)
      edits.push_back(std::move(**edit));
  }
  for (auto &edit : edits)
    edit.apply();
  return success();
}

std::unique_ptr<Pass>
bishengir::vector::createSimplifyVectorFunctionArgumentsPass(
    SymbolScope scope) {
  return std::make_unique<SimplifyVectorFunctionArgumentsPass>(scope);
}
