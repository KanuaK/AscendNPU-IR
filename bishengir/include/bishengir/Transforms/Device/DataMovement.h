//===- DataMovement.h --- Ascend NPU compiler --------------------*- C++
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_TRANSFORMS_DEVICE_DATAMOVEMENT_H
#define BISHENGIR_TRANSFORMS_DEVICE_DATAMOVEMENT_H

#include "llvm/ADT/StringRef.h"

namespace mlir {
class OpPassManager;
}

namespace bishengir::device {
/// In a module pipeline, materialize the RegBase MIX exchange before splitting
/// the kernel. The two endpoints remain visible while inserting and marking
/// coupled buffers, selecting load/store and placing Fixpipe for accumulator
/// consumers.
void addRegBaseDataMovement(mlir::OpPassManager &pm, llvm::StringRef target);

/// Establish requested physical layouts, propagate them across supported
/// operations and fold redundant conversions before choosing transfers.
void addRegBaseLayoutConversions(mlir::OpPassManager &pm);
} // namespace bishengir::device

#endif // BISHENGIR_TRANSFORMS_DEVICE_DATAMOVEMENT_H
