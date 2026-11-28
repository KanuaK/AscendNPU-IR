//===- Tiling.h ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_TARGET_ABI_TILING_H
#define BISHENGIR_TARGET_ABI_TILING_H
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

namespace bishengir::abi {
#define GEN_PASS_DECL
#include "bishengir/Target/ABI/Passes.h.inc"

/// Pack i64 tiling values into matching host and device arguments in this
/// module. Embedding passes declare the dependencies of
/// createPackTilingDataPass in their getDependentDialects.
mlir::LogicalResult packTilingData(mlir::ModuleOp module,
                                   const PackTilingDataOptions &options);
std::unique_ptr<mlir::Pass>
createPackTilingDataPass(const PackTilingDataOptions &options = {});
std::unique_ptr<mlir::Pass> createConstantizeTilingDataPass();
} // namespace bishengir::abi
#endif
