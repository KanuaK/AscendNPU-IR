//===- Workspace.h --- Ascend NPU compiler --------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_TARGET_ABI_WORKSPACE_H
#define BISHENGIR_TARGET_ABI_WORKSPACE_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/LogicalResult.h"
#include <cstdint>

namespace mlir {
class OpPassManager;
}

namespace bishengir::abi {
/// Pack graph Host tiling results and emit the tiling-size callback for a
/// single kernel. The pass manager is anchored on a module.
void addTilingDataPacking(mlir::OpPassManager &pm, bool enableMultiKernel);

/// End of the highest addressed slot in one static workspace allocation,
/// in bytes, for the zero-argument Host workspace-size callback. Accepts
/// one or more nonnegative offsets in any order. Rejects empty slots,
/// negative sizes/offsets and signed 64-bit overflow. Empty allocations
/// contribute zero bytes regardless of the placement offset.
llvm::FailureOr<int64_t>
getWorkspaceAllocationEnd(llvm::ArrayRef<int64_t> slotOffsets,
                          int64_t allocationBytes);
} // namespace bishengir::abi

#endif // BISHENGIR_TARGET_ABI_WORKSPACE_H
