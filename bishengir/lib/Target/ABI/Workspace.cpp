//===- Workspace.cpp --- Ascend NPU compiler ------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Target/ABI/Workspace.h"

#include "llvm/Support/CheckedArithmetic.h"

llvm::FailureOr<int64_t>
bishengir::abi::getWorkspaceAllocationEnd(llvm::ArrayRef<int64_t> slotOffsets,
                                          int64_t allocationBytes) {
  if (slotOffsets.empty() || allocationBytes < 0)
    return llvm::failure();

  int64_t maxOffset = 0;
  for (int64_t offset : slotOffsets) {
    if (offset < 0)
      return llvm::failure();
    if (offset > maxOffset)
      maxOffset = offset;
  }

  if (allocationBytes == 0)
    return int64_t{0};

  auto end = llvm::checkedAdd(maxOffset, allocationBytes);
  if (!end)
    return llvm::failure();
  return *end;
}
