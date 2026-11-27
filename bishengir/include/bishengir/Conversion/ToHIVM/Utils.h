//===- Utils.h - Standard Linalg to HIVM Conversion Utilities ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_CONVERSION_TOHIVM_UTILS_H
#define BISHENGIR_CONVERSION_TOHIVM_UTILS_H

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <optional>

namespace bishengir::to_hivm {

/// Compute expand/collapse reassociation indices for inserting `expandDims`
/// into an output tensor/memref of rank `outRank`.
mlir::SmallVector<mlir::SmallVector<int64_t, 2>>
getReAssociation(mlir::ArrayRef<int64_t> expandDims, int64_t outRank);

/// Compute the expanded ShapedType obtained by inserting unit dimensions at
/// `dimsArr`, updating strided memref layouts when present.
mlir::Type getExpandShapeOpResType(mlir::ShapedType shapedType,
                                   mlir::ArrayRef<int64_t> dimsArr);

/// Create a `memref.expand_shape` or `tensor.expand_shape` inserting unit
/// dimensions at `dims` to match `targetType`'s rank.
mlir::Value createExpandShapeOp(mlir::PatternRewriter &rewriter,
                                mlir::Location loc, mlir::Value expandSrc,
                                mlir::ArrayRef<int64_t> dims,
                                mlir::ShapedType targetType,
                                bool hasPureBuffer);

/// Create a `tensor.collapse_shape` or `memref.collapse_shape` op.
mlir::Value createCollapseShapeOp(
    mlir::PatternRewriter &rewriter, mlir::Location loc,
    mlir::Value collapseSrc, mlir::Type resultType,
    mlir::SmallVector<mlir::SmallVector<int64_t, 2>> collapseDims,
    bool isPureTensor);

/// Create a `tensor.empty` or `memref.alloc` matching `source`'s shape with
/// `targetElemType`.
mlir::Value createEmptyOpWithTargetElemType(
    mlir::OpBuilder &builder, mlir::Location loc, mlir::Value source,
    mlir::Type targetElemType,
    std::optional<mlir::MemRefLayoutAttrInterface> layout = std::nullopt);

/// Create a `tensor.empty` or `memref.alloc` matching `source`'s shape and
/// element type.
mlir::Value createEmptyOp(mlir::OpBuilder &builder, mlir::Location loc,
                          mlir::Value source);

/// Broadcast a scalar operand into `brcInitVal` using `hivm.hir.vbrc`.
mlir::Value brcOperand(mlir::OpBuilder &b, mlir::Location loc,
                       mlir::Value scalarVal, mlir::Value brcInitVal,
                       bool registerBased);

/// Return true if `val` is treated as a scalar operand on the selected target.
bool isScalarOperand(mlir::Value val, bool registerBased);

/// Legalize invalid scalar operands on an `HIVMStructuredOp` via commutativity
/// or explicit `hivm.hir.vbrc`.
void convertInvalidScalarOperands(mlir::Operation *op,
                                  mlir::PatternRewriter &rewriter,
                                  bool registerBased);

/// Find the first `annotation.mark` user of `v` annotated by `name`.
std::optional<mlir::Operation *> getAnnotateOpWithAttr(mlir::Value v,
                                                       mlir::StringRef name);

/// Find all `annotation.mark` users of `v` annotated by `name`.
mlir::SmallVector<mlir::Operation *>
getAllAnnotateOpsWithAttr(mlir::Value v, mlir::StringRef name);

/// Reject legacy/foreign typed numeric attributes (for example HFusion dialect
/// attributes or non-Linalg `cast` attributes) so standard Linalg patterns
/// never silently drop them.
mlir::LogicalResult rejectForeignNumericAttrs(mlir::Operation *op,
                                              mlir::PatternRewriter &rewriter);

/// Result of extracting an `init_condition` for L1 MMAD-like ops.
struct MmadInitConditionResult {
  mlir::Value initCondition;
  mlir::Value updatedInit;
};

/// Extract the L0C `init_condition` (and updated init tensor when a zero-fill
/// initialization is stripped inside an eligible `scope.scope`).
MmadInitConditionResult
extractMmadInitCondition(mlir::Operation *matmulOp, mlir::Value initTensor,
                         mlir::PatternRewriter &rewriter);

} // namespace bishengir::to_hivm

#endif // BISHENGIR_CONVERSION_TOHIVM_UTILS_H
