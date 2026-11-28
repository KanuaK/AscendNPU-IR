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
/// Module-level tensor-to-memref anchor shared by the device routes, including
/// copy insertion, VF boundary handling and one-shot bufferization. Preserve
/// explicit memory spaces and all loop-carried aliases.
void addDeviceBufferization(mlir::OpPassManager &pm, bool registerBased);

/// Register-based targets may merge tensor VFs before simplifying arguments
/// (level 1), or merge bufferized VFs after memory effects are known (level 2).
/// Level 0 keeps the functions separate.
void addRegBaseBufferization(mlir::OpPassManager &pm, int vfMergeLevel);
} // namespace bishengir::bufferization

#endif // BISHENGIR_TRANSFORMS_BUFFERIZATION_BUFFERIZATION_H
