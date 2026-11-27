//===- ProtonScopes.h ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_EXTENSIONS_INSTRUMENTATION_PROTONSCOPES_H
#define BISHENGIR_EXTENSIONS_INSTRUMENTATION_PROTONSCOPES_H

#include "mlir/Support/LogicalResult.h"
#include "proton/Dialect/include/Dialect/Proton/IR/Dialect.h"
#include "llvm/ADT/SmallVector.h"
#include <cstdint>
#include <string>

namespace mlir {
class ModuleOp;
}

namespace bishengir::instrumentation {
struct ProtonScope {
  std::string name;
  int32_t parentId; // -1 for an outermost scope.
};

struct ProtonBoundary {
  mlir::triton::proton::RecordOp record;
  uint32_t scopeIndex;
};

struct ProtonScopes {
  llvm::SmallVector<ProtonScope> scopes;
  llvm::SmallVector<ProtonBoundary> boundaries;
};

/// Validate the A5 collector's nesting and scope limit before changing IR.
/// The descriptors own their names. Each boundary borrows one record and
/// indexes scopes. Use a record only until that operation is erased or moved
/// to a different scope. Descriptors remain valid after lowering the records.
mlir::FailureOr<ProtonScopes> analyzeProtonScopes(mlir::ModuleOp module);
} // namespace bishengir::instrumentation

#endif // BISHENGIR_EXTENSIONS_INSTRUMENTATION_PROTONSCOPES_H
