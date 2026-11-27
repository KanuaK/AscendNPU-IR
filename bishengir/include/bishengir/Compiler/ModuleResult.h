//===- ModuleResult.h ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_COMPILER_MODULERESULT_H
#define BISHENGIR_COMPILER_MODULERESULT_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"

namespace bishengir::compiler {
/// Publish the verified result of one compile attempt. Preserve the caller's
/// module identity, including its position in a parent operation. All new
/// attributes, properties, location and blocks come from the winning attempt.
/// An embedded destination must keep its symbol name and visibility. A change
/// is diagnosed before publication and leaves the destination intact.
/// Both modules share an MLIRContext. The result is a distinct, detached
/// module.
mlir::LogicalResult adoptModuleResult(mlir::ModuleOp destination,
                                      mlir::OwningOpRef<mlir::ModuleOp> result);
} // namespace bishengir::compiler

#endif // BISHENGIR_COMPILER_MODULERESULT_H
