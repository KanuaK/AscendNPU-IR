//===- StorageReuse.cpp --- Ascend NPU compiler ---------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Transforms/Memory/StorageReuse.h"

#include "llvm/Support/CheckedArithmetic.h"
#include <algorithm>

namespace bishengir::memory {

llvm::FailureOr<uint64_t> alignUpChecked(uint64_t value, uint64_t alignment) {
  if (alignment == 0)
    return llvm::failure();
  if (value == 0)
    return uint64_t{0};
  uint64_t rem = value % alignment;
  if (rem == 0)
    return value;
  uint64_t pad = alignment - rem;
  auto aligned = llvm::checkedAddUnsigned(value, pad);
  if (!aligned)
    return llvm::failure();
  return *aligned;
}

llvm::FailureOr<SectionalSplitResult>
computeSectionalSplit(llvm::ArrayRef<AddressRange> coveredBounds,
                      uint64_t entryOffset, uint64_t entrySize,
                      bool splitSectional) {
  if (coveredBounds.empty() || entrySize == 0)
    return llvm::failure();

  auto entryEnd = llvm::checkedAddUnsigned(entryOffset, entrySize);
  if (!entryEnd)
    return llvm::failure();

  uint64_t expectedOffset = coveredBounds.front().offset;
  for (const AddressRange &bound : coveredBounds) {
    if (bound.extent == 0 || bound.offset != expectedOffset)
      return llvm::failure();
    auto boundEnd = llvm::checkedAddUnsigned(bound.offset, bound.extent);
    if (!boundEnd)
      return llvm::failure();
    expectedOffset = *boundEnd;
  }

  const uint64_t sectionStart = coveredBounds.front().offset;
  const uint64_t sectionEnd = expectedOffset;
  if (entryOffset < sectionStart || *entryEnd > sectionEnd)
    return llvm::failure();

  SectionalSplitResult result;
  if (entryOffset > sectionStart)
    result.head = AddressRange{sectionStart, entryOffset - sectionStart};
  if (*entryEnd < sectionEnd)
    result.tail = AddressRange{*entryEnd, sectionEnd - *entryEnd};

  if (splitSectional) {
    for (size_t i = 0; i < coveredBounds.size(); ++i) {
      const AddressRange &bound = coveredBounds[i];
      const uint64_t boundEnd = bound.offset + bound.extent;
      const uint64_t begin = std::max(entryOffset, bound.offset);
      const uint64_t end = std::min(*entryEnd, boundEnd);
      if (begin < end)
        result.entrySlices.push_back(
            SectionalSplitSlice{begin, end - begin, i});
    }
  } else {
    result.entrySlices.push_back(
        SectionalSplitSlice{entryOffset, entrySize, /*sourceIndex=*/0});
  }

  if (result.entrySlices.empty())
    return llvm::failure();
  return result;
}

std::optional<uint64_t> findAlignedResidueOffset(AddressRange bound,
                                                 uint64_t residue,
                                                 uint64_t period,
                                                 uint64_t align) {
  if (bound.extent == 0 || period == 0 || align == 0 || period % align != 0 ||
      residue >= period)
    return std::nullopt;
  auto boundEnd = llvm::checkedAddUnsigned(bound.offset, bound.extent);
  if (!boundEnd)
    return std::nullopt;

  auto alignedOffset = alignUpChecked(bound.offset, align);
  if (llvm::failed(alignedOffset))
    return std::nullopt;

  const uint64_t currentResidue = *alignedOffset % period;
  const uint64_t adjustment = residue >= currentResidue
                                  ? (residue - currentResidue)
                                  : (period - currentResidue + residue);
  auto candidate = llvm::checkedAddUnsigned(*alignedOffset, adjustment);
  if (!candidate || *candidate >= *boundEnd || (*candidate % align) != 0)
    return std::nullopt;
  return *candidate;
}

llvm::FailureOr<SequentialStorage>
planSequentialStorage(llvm::ArrayRef<uint64_t> sizes, uint64_t alignment,
                      uint64_t capacity) {
  if (!alignment)
    return llvm::failure();
  SequentialStorage plan;
  plan.offsets.reserve(sizes.size());
  for (uint64_t size : sizes) {
    auto aligned = alignUpChecked(size, alignment);
    if (llvm::failed(aligned) || *aligned > capacity - plan.totalSize)
      return llvm::failure();
    plan.offsets.push_back(plan.totalSize);
    plan.totalSize += *aligned;
  }
  return plan;
}

} // namespace bishengir::memory
