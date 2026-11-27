//===- CorePartition.h - MIX split helpers -------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_TRANSFORMS_DEVICE_COREPARTITION_H
#define BISHENGIR_TRANSFORMS_DEVICE_COREPARTITION_H

#include "bishengir/Dialect/HIVM/IR/HIVM.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Support/LogicalResult.h"

#include <optional>
#include <utility>

namespace mlir {
namespace hivm {
class TCoreRatioAttr;

/// Inspect or update the placement explicitly recorded by the device op.
std::optional<TCoreType> getExplicitCoreType(Operation *op);
void setExplicitCoreType(Operation *op, TCoreType core);

/// Resolve flexible operations after function classification. Each operation
/// is queried before applying the function fallback. On a split half,
/// specializeBoth also resolves operations that originally ran on both cores.
void resolveFlexibleCoreTypes(
    func::FuncOp func, bool specializeBoth = false,
    TFuncCoreType defaultCoreType = TFuncCoreType::AIC_OR_AIV);

/// Verify that a mixed function or split core half has no required work when
/// its core_ratio reserves zero instances of that core.
LogicalResult verifyCoreRatio(func::FuncOp func);

bool isSingleCoreRatio(TCoreRatioAttr ratio);

/// Rename the original function to AIC and clone an AIV function. Validate
/// symbol uses and preserve a private MIX declaration for host callers.
/// Return the AIC/AIV pair; each caller must prune the two bodies.
FailureOr<std::pair<func::FuncOp, func::FuncOp>>
createSplitMixFunctions(func::FuncOp func);

} // namespace hivm
} // namespace mlir

#endif // BISHENGIR_TRANSFORMS_DEVICE_COREPARTITION_H
