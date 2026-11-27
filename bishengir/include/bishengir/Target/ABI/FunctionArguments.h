//===- FunctionArguments.h ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_TARGET_ABI_FUNCTIONARGUMENTS_H
#define BISHENGIR_TARGET_ABI_FUNCTIONARGUMENTS_H
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/BitVector.h"
#include <optional>
namespace bishengir::abi {
/// A validated edit to a local function signature and all its direct calls.
struct ArgumentRemoval {
  mlir::func::FuncOp function;
  llvm::BitVector positions;
  llvm::SmallVector<mlir::func::CallOp> calls;
  void apply();
};
/// A missing plan means some use escapes. An inconsistent direct call emits
/// a diagnostic. No IR is modified until apply().
llvm::FailureOr<std::optional<ArgumentRemoval>>
planArgumentRemoval(mlir::func::FuncOp function, llvm::BitVector positions);
} // namespace bishengir::abi
#endif
