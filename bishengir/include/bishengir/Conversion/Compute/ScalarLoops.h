//===- ScalarLoops.h ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_CONVERSION_COMPUTE_SCALARLOOPS_H
#define BISHENGIR_CONVERSION_COMPUTE_SCALARLOOPS_H
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "llvm/Support/LogicalResult.h"
namespace mlir {
class PatternRewriter;
class OpBuilder;
namespace linalg {
class LinalgOp;
}
} // namespace mlir
namespace bishengir::compute {
/// Clone a verified Linalg scalar body at a loop point. The caller provides
/// its input/accumulator arguments and the induction variables for
/// linalg.index.
mlir::SmallVector<mlir::Value> inlineScalarBody(mlir::OpBuilder &builder,
                                                mlir::linalg::LinalgOp op,
                                                mlir::ValueRange arguments,
                                                mlir::ValueRange indices);
/// Preserve the scalar region, indexing maps and initial destinations of a
/// structured operation when no device instruction implements its semantics.
llvm::LogicalResult lowerToScalarLoops(mlir::linalg::LinalgOp op,
                                       mlir::PatternRewriter &rewriter);
} // namespace bishengir::compute
#endif
