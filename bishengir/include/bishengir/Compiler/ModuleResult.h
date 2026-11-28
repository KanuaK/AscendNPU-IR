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
#include "llvm/ADT/STLFunctionalExtras.h"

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

/// Invoke a whole compiler from inside an MLIR pass. The callback owns its
/// input in a separate context and returns the winning module in that context.
/// The caller receives diagnostics, including their locations and notes. Only
/// a verified result is published, preserving the caller's module identity.
/// The callback inherits the caller's dialect registry and external models.
/// The caller registers the input dialects and the models its pipeline uses.
/// The enclosing pass declares the output dialects it can introduce.
using CompileModule =
    llvm::function_ref<mlir::FailureOr<mlir::OwningOpRef<mlir::ModuleOp>>(
        mlir::OwningOpRef<mlir::ModuleOp>)>;
mlir::LogicalResult runIsolatedCompile(mlir::ModuleOp caller,
                                       CompileModule compile);
} // namespace bishengir::compiler

#endif // BISHENGIR_COMPILER_MODULERESULT_H
