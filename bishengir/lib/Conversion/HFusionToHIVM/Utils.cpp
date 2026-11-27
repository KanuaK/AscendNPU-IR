//===- Utils.cpp - HFusion to HIVM Utilities --------------------*- C++ -*-===//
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

#include "bishengir/Conversion/HFusionToHIVM/Utils.h"
#include "bishengir/Conversion/ToHIVM/Utils.h"

#include "llvm/Support/ErrorHandling.h"

namespace mlir {
namespace hfusion_conversion_utils {

Type getExpandShapeOpResType(ShapedType shapedType, ArrayRef<int64_t> dimsArr) {
  return bishengir::to_hivm::getExpandShapeOpResType(shapedType, dimsArr);
}

Value createCollapseShapeOp(PatternRewriter &rewriter, Location loc,
                            Value collapseSrc, Type resultType,
                            SmallVector<SmallVector<int64_t, 2>> collapseDims,
                            bool isPureTensor) {
  return bishengir::to_hivm::createCollapseShapeOp(
      rewriter, loc, collapseSrc, resultType, std::move(collapseDims),
      isPureTensor);
}

hivm::RoundMode mapRoundModeHFusionToHiVM(hfusion::RoundMode hsRndMode) {
  switch (hsRndMode) {
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
  case (hfusion::RoundMode::HYBRID):
    return hivm::RoundMode::HYBRID;
#endif
  case (hfusion::RoundMode::RINT):
    return hivm::RoundMode::RINT;
  case (hfusion::RoundMode::ROUND):
    return hivm::RoundMode::ROUND;
  case (hfusion::RoundMode::CEIL):
    return hivm::RoundMode::CEIL;
  case (hfusion::RoundMode::FLOOR):
    return hivm::RoundMode::FLOOR;
  case (hfusion::RoundMode::TRUNC):
    return hivm::RoundMode::TRUNC;
  case (hfusion::RoundMode::ODD):
    return hivm::RoundMode::ODD;
  case (hfusion::RoundMode::TRUNCWITHOVERFLOW):
    return hivm::RoundMode::TRUNCWITHOVERFLOW;
  }
  llvm::report_fatal_error("unsupported hfusion::RoundMode");
}

hivm::UnsignedMode
mapUnsignedModeHFusionToHiVM(hfusion::UnsignedMode hsUniMode) {
  switch (hsUniMode) {
  case (hfusion::UnsignedMode::SI2SI):
    return hivm::UnsignedMode::SI2SI;
  case (hfusion::UnsignedMode::SI2UI):
    return hivm::UnsignedMode::SI2UI;
  case (hfusion::UnsignedMode::UI2SI):
    return hivm::UnsignedMode::UI2SI;
  case (hfusion::UnsignedMode::UI2UI):
    return hivm::UnsignedMode::UI2UI;
  }
  llvm::report_fatal_error("unsupported hfusion::UnsignedMode");
}

} // namespace hfusion_conversion_utils
} // namespace mlir
