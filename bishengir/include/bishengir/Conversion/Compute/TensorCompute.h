//===- TensorCompute.h ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_CONVERSION_COMPUTE_TENSORCOMPUTE_H
#define BISHENGIR_CONVERSION_COMPUTE_TENSORCOMPUTE_H
namespace mlir {
class Operation;
class RewritePatternSet;
} // namespace mlir
namespace bishengir::compute {
/// Lower ranked tensor operations into destination-style standard Linalg.
/// Scalars in control flow and reduction bodies keep their original semantics.
void populateArithmetic(mlir::RewritePatternSet &patterns);
void populateMath(mlir::RewritePatternSet &patterns);
/// Elementwise tensor arith/math operations with a scalar form can preserve
/// their types, attributes and signedness in a standard Linalg region.
bool canScalarizeTensorElementwise(mlir::Operation *op);
void populateTensorElementwiseFallback(mlir::RewritePatternSet &patterns);
} // namespace bishengir::compute
#endif
