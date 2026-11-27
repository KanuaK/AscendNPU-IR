//===- ModuleResult.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Compiler/ModuleResult.h"
#include <cassert>

mlir::LogicalResult bishengir::compiler::adoptModuleResult(
    mlir::ModuleOp destination, mlir::OwningOpRef<mlir::ModuleOp> result) {
  mlir::ModuleOp source = *result;
  assert(destination && source && source != destination &&
         source.getContext() == destination.getContext() &&
         !source->getBlock());
  if (destination->getBlock() &&
      (destination.getSymNameAttr() != source.getSymNameAttr() ||
       destination.getSymVisibilityAttr() != source.getSymVisibilityAttr()))
    return destination.emitError(
        "compilation changed the name or visibility of an embedded module");

  destination->setDiscardableAttrs(source->getDiscardableAttrDictionary());
  destination->copyProperties(source->getPropertiesStorage());
  destination->setLoc(source.getLoc());
  destination.getBodyRegion().takeBody(source.getBodyRegion());
  return mlir::success();
}
