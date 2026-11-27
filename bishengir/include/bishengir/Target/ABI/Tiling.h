//===- Tiling.h ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_TARGET_ABI_TILING_H
#define BISHENGIR_TARGET_ABI_TILING_H
#include "mlir/Pass/Pass.h"

namespace mlir {
class OpPassManager;
}

namespace bishengir::abi {
#define GEN_PASS_DECL
#include "bishengir/Target/ABI/Passes.h.inc"

/// Pack graph Host tiling results and emit the tiling-size callback for a
/// single kernel. The pass manager is anchored on a module.
void addTilingDataPacking(mlir::OpPassManager &pm, bool enableMultiKernel);

/// Pack i64 tiling values into the host/device calling convention. Both the
/// legacy CLI and the compiler's native pipeline construct these same passes.
std::unique_ptr<mlir::Pass>
createPackTilingDataPass(const PackTilingDataOptions &options = {});
std::unique_ptr<mlir::Pass> createConstantizeTilingDataPass();
} // namespace bishengir::abi
#endif
