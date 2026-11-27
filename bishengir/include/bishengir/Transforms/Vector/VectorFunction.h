//===- VectorFunction.h --- Ascend NPU compiler --------------------*- C++
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_TRANSFORMS_VECTOR_VECTORFUNCTION_H
#define BISHENGIR_TRANSFORMS_VECTOR_VECTORFUNCTION_H

#include "llvm/Support/LogicalResult.h"
#include <memory>

namespace mlir {
class ModuleOp;
class Operation;
class Pass;
} // namespace mlir

namespace bishengir::vector {
enum class SymbolScope { PrivateOnly, ClosedDeviceModule };
struct FusionOptions {
  int level = 1;
  int maxFunctions = 4;
  bool (*additionalMemoryOp)(mlir::Operation *) = nullptr;
  SymbolScope scope = SymbolScope::PrivateOnly;
};
/// Fuse single-use vector functions owned by the same caller. Respect core
/// placement, memory dependencies, global effects and synchronization.
llvm::LogicalResult mergeVectorFunctions(mlir::ModuleOp module,
                                         FusionOptions options = {});
std::unique_ptr<mlir::Pass>
createMergeVectorFunctionsPass(FusionOptions options = {});

/// Remove unused arguments from defined local vector functions if all symbol
/// uses are known direct calls. Preserve argument attributes and update every
/// call. Device entries, address-taken VFs and declarations retain their ABI.
/// ClosedDeviceModule also permits direct-only calls to marked public VFs
/// inside a complete device module. Invoke at module scope.
llvm::LogicalResult
simplifyVectorFunctionArguments(mlir::ModuleOp module,
                                SymbolScope scope = SymbolScope::PrivateOnly);
std::unique_ptr<mlir::Pass> createSimplifyVectorFunctionArgumentsPass(
    SymbolScope scope = SymbolScope::PrivateOnly);
} // namespace bishengir::vector

#endif // BISHENGIR_TRANSFORMS_VECTOR_VECTORFUNCTION_H
