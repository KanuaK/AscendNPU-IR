//===- BufferAliases.h ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_ANALYSIS_ACCESS_BUFFERALIASES_H
#define BISHENGIR_ANALYSIS_ACCESS_BUFFERALIASES_H

#include "mlir/IR/Value.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

namespace bishengir::access {

struct BufferAlias {
  mlir::Value value;
  bool conditional;
};

/// Alias relations for a kernel's storage planning. A conditional alias
/// participates in liveness but cannot justify forcing two allocations into
/// the same storage. A newly observed conditional path persists on an existing
/// relation even when it is visited again through an unconditional edge.
class BufferAliases {
public:
  void relate(mlir::Value lhs, mlir::Value rhs, bool conditional);

  /// Recorded aliases in discovery order. The result is valid until relate().
  llvm::ArrayRef<BufferAlias> get(mlir::Value value) const;

private:
  llvm::DenseMap<mlir::Value, llvm::SmallVector<BufferAlias>> entries;
};

} // namespace bishengir::access
#endif // BISHENGIR_ANALYSIS_ACCESS_BUFFERALIASES_H
