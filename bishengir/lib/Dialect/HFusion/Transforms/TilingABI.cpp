//===- TilingABI.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HFusion/Transforms/Passes.h"
#include "bishengir/Target/ABI/Tiling.h"

namespace mlir::hfusion {
std::unique_ptr<Pass>
createPackTilingDataPass(const PackTilingDataOptions &options) {
  ::bishengir::abi::PackTilingDataOptions native;
  native.includeSymbols = options.includeSymbols;
  native.emitGetTilingStructSizeFunction =
      options.emitGetTilingStructSizeFunction;
  native.packTilingKey = options.packTilingKey;
  return ::bishengir::abi::createPackTilingDataPass(native);
}

std::unique_ptr<Pass> createConstantizeTilingDataPass() {
  return ::bishengir::abi::createConstantizeTilingDataPass();
}
} // namespace mlir::hfusion
