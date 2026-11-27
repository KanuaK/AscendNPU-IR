//===- StorageReuse.h --- Ascend NPU compiler ---------------------*- C++
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_TRANSFORMS_MEMORY_STORAGEREUSE_H
#define BISHENGIR_TRANSFORMS_MEMORY_STORAGEREUSE_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/LogicalResult.h"
#include <cstddef>
#include <cstdint>
#include <optional>

namespace bishengir::memory {

/// Half-open address range [offset, offset + extent) in caller-chosen units
/// (for example bytes or bits).
struct AddressRange {
  uint64_t offset = 0;
  uint64_t extent = 0;
};

/// One placed sub-range aligned to an underlying outline bound.
struct SectionalSplitSlice {
  uint64_t offset = 0;
  uint64_t extent = 0;
  size_t sourceIndex = 0;
};

/// Result of splitting a contiguous sequence of outline bounds around a
/// placement [entryOffset, entryOffset + entrySize).
struct SectionalSplitResult {
  std::optional<AddressRange> head;
  llvm::SmallVector<SectionalSplitSlice, 4> entrySlices;
  std::optional<AddressRange> tail;
};

/// Align `value` up to a multiple of `alignment` without unsigned wraparound.
/// Fails when `alignment == 0` or the aligned value overflows uint64_t.
llvm::FailureOr<uint64_t> alignUpChecked(uint64_t value, uint64_t alignment);

/// Compute the head, entry, and tail segments for placing
/// [entryOffset, entryOffset + entrySize) over contiguous `coveredBounds`.
/// When `splitSectional` is true, `entrySlices` partitions the placed range
/// along each covered bound's boundaries; otherwise it returns a single merged
/// slice spanning [entryOffset, entryOffset + entrySize). Fails on empty
/// bounds, zero size, non-contiguous or overflowing bounds, or out-of-range
/// placement.
llvm::FailureOr<SectionalSplitResult>
computeSectionalSplit(llvm::ArrayRef<AddressRange> coveredBounds,
                      uint64_t entryOffset, uint64_t entrySize,
                      bool splitSectional);

/// Return the smallest offset inside `bound` that is aligned to `align` and
/// congruent to `residue` modulo `period`, or std::nullopt if none exists or
/// inputs are invalid/overflow. The bank period must be a multiple of
/// alignment.
std::optional<uint64_t> findAlignedResidueOffset(AddressRange bound,
                                                 uint64_t residue,
                                                 uint64_t period,
                                                 uint64_t align);

/// Sequential placements in caller-provided units. Each allocation reserves its
/// aligned size. Zero-size allocations preserve the current cursor.
struct SequentialStorage {
  llvm::SmallVector<uint64_t> offsets;
  uint64_t totalSize = 0;
};
llvm::FailureOr<SequentialStorage>
planSequentialStorage(llvm::ArrayRef<uint64_t> sizes, uint64_t alignment,
                      uint64_t capacity);

} // namespace bishengir::memory

#endif // BISHENGIR_TRANSFORMS_MEMORY_STORAGEREUSE_H
