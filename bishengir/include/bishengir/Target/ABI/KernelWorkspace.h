//===- KernelWorkspace.h --- Ascend NPU compiler --------------------*- C++
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_TARGET_ABI_KERNELWORKSPACE_H
#define BISHENGIR_TARGET_ABI_KERNELWORKSPACE_H

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/LogicalResult.h"
#include <cstdint>
#include <optional>
#include <string>

namespace mlir::func {
class FuncOp;
}

namespace bishengir::abi {
/// Both halves of a split RegBase kernel have the same launch entry name.
llvm::FailureOr<llvm::StringRef> getWorkspaceOwner(mlir::func::FuncOp kernel,
                                                   bool registerBased);
/// An explicit Host binding takes precedence over the conventional name.
std::string getWorkspaceCallbackName(mlir::func::FuncOp kernel,
                                     llvm::StringRef owner);
/// Recognize the existing zero-argument Host ABI and its constant byte count.
std::optional<int64_t>
getStaticWorkspaceCallbackBytes(mlir::func::FuncOp function);
} // namespace bishengir::abi
#endif
