//===- FunctionArguments.cpp
//------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Target/ABI/FunctionArguments.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/SmallPtrSet.h"

using namespace mlir;
using namespace bishengir::abi;

llvm::FailureOr<std::optional<ArgumentRemoval>>
bishengir::abi::planArgumentRemoval(func::FuncOp function,
                                    llvm::BitVector positions) {
  ArgumentRemoval edit{function, std::move(positions), {}};
  if (edit.positions.size() != function.getNumArguments() ||
      function.isDeclaration())
    return function.emitOpError("invalid argument removal plan");
  for (int i = edit.positions.find_first(); i >= 0;
       i = edit.positions.find_next(i))
    if (!function.getArgument(i).use_empty())
      return function.emitOpError("cannot remove a live argument");
  auto uses = function.getSymbolUses(function->getParentOp());
  if (!uses)
    return std::optional<ArgumentRemoval>{};
  llvm::SmallPtrSet<Operation *, 8> seen;
  for (const auto &use : *uses) {
    auto call = dyn_cast<func::CallOp>(use.getUser());
    if (!call || use.getSymbolRef() != call.getCalleeAttr() ||
        SymbolTable::lookupNearestSymbolFrom(call, call.getCalleeAttr()) !=
            function.getOperation() ||
        !seen.insert(call.getOperation()).second)
      return std::optional<ArgumentRemoval>{};
    if (!llvm::equal(call.getOperandTypes(), function.getArgumentTypes()))
      return call.emitOpError(
          "argument types do not match the called function");
    if (auto attr = call->getAttr("arg_attrs")) {
      auto array = dyn_cast<ArrayAttr>(attr);
      if (!array || array.size() != function.getNumArguments())
        return call.emitOpError(
            "expected one argument attribute dictionary per operand");
    }
    edit.calls.push_back(call);
  }
  return std::optional<ArgumentRemoval>(std::move(edit));
}

void ArgumentRemoval::apply() {
  for (func::CallOp call : calls) {
    if (auto attrs = call->getAttrOfType<ArrayAttr>("arg_attrs")) {
      SmallVector<Attribute> kept;
      for (auto [i, attr] : llvm::enumerate(attrs))
        if (!positions.test(i))
          kept.push_back(attr);
      call->setAttr("arg_attrs", ArrayAttr::get(function.getContext(), kept));
    }
    call->eraseOperands(positions);
  }
  function.eraseArguments(positions);
}
