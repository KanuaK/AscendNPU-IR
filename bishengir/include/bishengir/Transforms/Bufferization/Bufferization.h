//===- Bufferization.h --- Ascend NPU compiler --------------------*- C++
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_TRANSFORMS_BUFFERIZATION_BUFFERIZATION_H
#define BISHENGIR_TRANSFORMS_BUFFERIZATION_BUFFERIZATION_H

namespace mlir {
class OpPassManager;
}

namespace bishengir::bufferization {
/// Add the tensor-to-memref passes shared by all device routes. This anchor
/// handles copies and loop-carried aliases. It leaves VF grouping unchanged.
void addDeviceBufferization(mlir::OpPassManager &pm, bool registerBased);

enum class VFMergePhase { Disabled, BeforeBufferization, AfterBufferization };

/// The numeric compiler option historically selects a merge only at 1 or 2.
VFMergePhase getVFMergePhase(int option);

/// Surround the common anchor with VF argument simplification and, when
/// selected, exactly one merge on tensor or buffer IR.
void addRegBaseBufferization(mlir::OpPassManager &pm, VFMergePhase phase);
} // namespace bishengir::bufferization

#endif // BISHENGIR_TRANSFORMS_BUFFERIZATION_BUFFERIZATION_H
