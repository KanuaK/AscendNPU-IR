//===- ScalarLoops.h ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_CONVERSION_COMPUTE_SCALARLOOPS_H
#define BISHENGIR_CONVERSION_COMPUTE_SCALARLOOPS_H
#include "llvm/Support/LogicalResult.h"
namespace mlir {
class PatternRewriter;
namespace linalg {
class LinalgOp;
}
} // namespace mlir
namespace bishengir::compute {
/// Preserve the scalar region, indexing maps and initial destinations of a
/// structured operation when no device instruction implements its semantics.
llvm::LogicalResult lowerToScalarLoops(mlir::linalg::LinalgOp op,
                                       mlir::PatternRewriter &rewriter);
} // namespace bishengir::compute
#endif
