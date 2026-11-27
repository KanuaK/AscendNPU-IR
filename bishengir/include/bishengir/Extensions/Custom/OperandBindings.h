//===- OperandBindings.h ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_EXTENSIONS_CUSTOM_OPERANDBINDINGS_H
#define BISHENGIR_EXTENSIONS_CUSTOM_OPERANDBINDINGS_H

#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Support/LogicalResult.h"
#include <optional>

namespace bishengir::custom {
enum class InplaceBindingForm { IndexOnly, IndexOrByteView };

struct InplaceBinding {
  mlir::IntegerAttr outputIndex;
  mlir::AffineMapAttr byteView;

  /// Return an in-range operand number without truncating an arbitrary-width
  /// attribute. Negative indices and indices outside the operand list fail.
  std::optional<unsigned> getOutputIndex(unsigned numOutputs) const;
};

/// Decode an inplace_outs input binding. A missing or malformed binding has
/// no value. The caller checks presence separately when issuing diagnostics.
std::optional<InplaceBinding> decodeInplaceBinding(mlir::Attribute binding,
                                                   InplaceBindingForm form);
/// Flatten output coordinates with the row-major pitches of a static byte view.
/// Return failure when the map is incompatible with the shape or its affine
/// coefficients cannot be safely represented during linearization.
mlir::FailureOr<mlir::AffineExpr>
linearizeByteView(mlir::AffineMap coordinates, llvm::ArrayRef<int64_t> shape);
} // namespace bishengir::custom

#endif // BISHENGIR_EXTENSIONS_CUSTOM_OPERANDBINDINGS_H
