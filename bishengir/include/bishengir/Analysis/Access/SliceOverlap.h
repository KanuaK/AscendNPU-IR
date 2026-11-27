//===- SliceOverlap.h --- Ascend NPU compiler --------------------*- C++
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_ANALYSIS_ACCESS_SLICEOVERLAP_H
#define BISHENGIR_ANALYSIS_ACCESS_SLICEOVERLAP_H

namespace mlir {
class HyperrectangularSlice;
}

namespace bishengir::access {
/// Slices must describe the same logical base in the same coordinate system.
/// A true result proves that no element belongs to both slices. A false
/// result also covers rank mismatches, unprovable bounds and unsupported
/// strides. A known empty slice has no conflict.
bool areProvablyDisjoint(const mlir::HyperrectangularSlice &lhs,
                         const mlir::HyperrectangularSlice &rhs);
} // namespace bishengir::access

#endif // BISHENGIR_ANALYSIS_ACCESS_SLICEOVERLAP_H
