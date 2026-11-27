//===- StoragePlan.h --- Ascend NPU compiler --------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_TRANSFORMS_MEMORY_STORAGEPLAN_H
#define BISHENGIR_TRANSFORMS_MEMORY_STORAGEPLAN_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/LogicalResult.h"
#include <cstdint>

namespace mlir {
class MemRefType;
}

namespace bishengir::memory {
/// Storage elements required by a static layout. Strided layouts include
/// offsets and gaps. Tiled layouts reserve their physical bounding shape.
llvm::FailureOr<int64_t> getStaticStorageElements(mlir::MemRefType type);

/// Storage span for a contiguous, statically shaped buffer. Pack elements at
/// the specified physical bit width and round the final span up to whole bytes.
/// The empty shape describes one scalar. A zero extent gives a zero span.
/// Unknown or negative extents, nonpositive element sizes and overflow fail.
llvm::FailureOr<int64_t>
getContiguousStorageBytes(llvm::ArrayRef<int64_t> shape, int64_t elementBits);
} // namespace bishengir::memory

#endif // BISHENGIR_TRANSFORMS_MEMORY_STORAGEPLAN_H
