//===- TritonKernel.h --- Ascend NPU compiler --------------------*- C++
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_FRONTEND_TRITONKERNEL_H
#define BISHENGIR_FRONTEND_TRITONKERNEL_H

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/LogicalResult.h"

namespace mlir {
class ModuleOp;
class NamedAttribute;
class Operation;
class OpBuilder;
class Location;
namespace func {
class CallOp;
}
} // namespace mlir

namespace bishengir::frontend {
/// Return whether the pre-tiled frontend understands this legacy attribute.
bool canImportTritonComputeAttribute(mlir::Operation *op,
                                     mlir::NamedAttribute attr);
/// Translate adapter-only rounding and indexed reduction conventions into
/// explicit arithmetic or real input pairs before device lowering.
void importTritonComputeHints(mlir::ModuleOp module);
/// Recognize external adapter print/assert calls and materialize their device
/// effects. A private declaration may have multiple call sites.
void emitTritonPrintPrefix(mlir::OpBuilder &builder, mlir::Location loc,
                           llvm::StringRef message);
bool isTritonDebugCall(mlir::func::CallOp call);
llvm::LogicalResult importTritonDebugCalls(mlir::ModuleOp module);
/// Translate ttadapter kernel entry, hidden workspace and sync-lock arguments
/// to HACC ABI attributes; propagate the target's memref argument convention.
/// Run after import of calls that materialize device custom operations.
/// Validate all hidden argument indices before changing argument attributes.
/// When requested by the launcher, prepend the FFTS address after labeling
/// the original adapter operands. The graph frontend inserts it in its own
/// stage.
llvm::LogicalResult importTritonKernelABI(mlir::ModuleOp module,
                                          bool prependFFTS = false);
} // namespace bishengir::frontend

#endif // BISHENGIR_FRONTEND_TRITONKERNEL_H
