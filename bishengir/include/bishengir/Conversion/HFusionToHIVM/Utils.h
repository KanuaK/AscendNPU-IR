//===- Utils.h - HFusion to HIVM Conversion Utilities ------------*- C++-*-===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_CONVERSION_HFUSIONTOHIVM_UTILS_H
#define BISHENGIR_CONVERSION_HFUSIONTOHIVM_UTILS_H

#include "bishengir/Conversion/ToHIVM/Utils.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

namespace mlir {
namespace hfusion_conversion_utils {

/// Use ins shapedType of linalg op to expand.
/// Insert 1 into shape in axis of dimsArr, and update strides if stridedLayout
/// exists.
Type getExpandShapeOpResType(ShapedType shapedType, ArrayRef<int64_t> dimsArr);

template <typename ConcreteOp>
std::enable_if_t<
    std::is_same<ConcreteOp, linalg::ReduceOp>::value ||
        std::is_same<ConcreteOp, linalg::BroadcastOp>::value ||
        std::is_same<ConcreteOp, hfusion::ReduceWithIndexOp>::value,
    Value>
createExpandShapeOp(ConcreteOp op, PatternRewriter &rewriter, Value expandSrc,
                    ShapedType targetType) {
  return bishengir::to_hivm::createExpandShapeOp(
      rewriter, op.getLoc(), expandSrc, op.getDimensions(), targetType,
      op.hasPureBufferSemantics());
}

Value createCollapseShapeOp(PatternRewriter &rewriter, Location loc,
                            Value collapseSrc, Type resultType,
                            SmallVector<SmallVector<int64_t, 2>> collapseDims,
                            bool isPureTensor);

hivm::RoundMode mapRoundModeHFusionToHiVM(hfusion::RoundMode hsRndMode);

hivm::UnsignedMode
mapUnsignedModeHFusionToHiVM(hfusion::UnsignedMode hsUniMode);

} // namespace hfusion_conversion_utils
} // namespace mlir

#endif // BISHENGIR_CONVERSION_HFUSIONTOHIVM_UTILS_H
