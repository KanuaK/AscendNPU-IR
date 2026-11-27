//===- BlockSyncPolicy.h ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_DIALECT_HIVM_IR_BLOCKSYNCPOLICY_H
#define BISHENGIR_DIALECT_HIVM_IR_BLOCKSYNCPOLICY_H

#include "mlir/IR/DialectInterface.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/LogicalResult.h"

namespace mlir {
class NamedAttribute;
namespace func {
class FuncOp;
}
namespace hivm {
/// A MIX function with this unit attribute synchronizes the users of individual
/// matmul and outlined compute calls. Other MIX functions plan events from
/// overlapping workspace accesses.
inline constexpr llvm::StringLiteral kSyncAtComputeUsers =
    "hivm.sync_at_compute_users";

/// A producer dialect can interpret a legacy function attribute at import or
/// when a client invokes the synchronization pass directly on older IR.
class BlockSyncPolicyDialectInterface
    : public DialectInterface::Base<BlockSyncPolicyDialectInterface> {
public:
  explicit BlockSyncPolicyDialectInterface(Dialect *dialect) : Base(dialect) {}
  virtual bool requestsSyncAtComputeUsers(NamedAttribute attribute) const = 0;
};

llvm::FailureOr<bool> syncAtComputeUsers(func::FuncOp function);
} // namespace hivm
} // namespace mlir
#endif
