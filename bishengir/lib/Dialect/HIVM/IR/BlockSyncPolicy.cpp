//===- BlockSyncPolicy.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HIVM/IR/BlockSyncPolicy.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"

using namespace mlir;

FailureOr<bool> hivm::syncAtComputeUsers(func::FuncOp function) {
  if (Attribute marker = function->getAttr(kSyncAtComputeUsers)) {
    if (!isa<UnitAttr>(marker))
      return function.emitOpError()
             << kSyncAtComputeUsers << " must be a unit attribute";
    return true;
  }
  for (NamedAttribute attribute : function->getAttrs()) {
    auto *model =
        attribute.getValue()
            .getDialect()
            .getRegisteredInterface<BlockSyncPolicyDialectInterface>();
    if (model && model->requestsSyncAtComputeUsers(attribute))
      return true;
  }
  return false;
}
