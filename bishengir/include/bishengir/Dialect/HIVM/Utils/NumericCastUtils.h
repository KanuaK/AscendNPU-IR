//===- NumericCastUtils.h - Unified MLIR/HIVM numeric cast utils -*- C++
//-*-===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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

#ifndef BISHENGIR_DIALECT_HIVM_UTILS_NUMERICCASTUTILS_H
#define BISHENGIR_DIALECT_HIVM_UTILS_NUMERICCASTUTILS_H

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectInterface.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/StringRef.h"

#include <optional>

namespace mlir {
namespace hivm {

/// Canonical attribute names attached to scalar/vector MLIR cast and rounding
/// ops in the native HIVM vectorization route.
constexpr llvm::StringLiteral kCastRoundModeAttrName = "round_mode";
constexpr llvm::StringLiteral kCastUnsignedModeAttrName = "unsigned_mode";
constexpr llvm::StringLiteral kCastEnableSaturateAttrName = "enable_saturate";
constexpr llvm::StringLiteral kCastEnableOverflowAttrName = "enable_overflow";

/// Normalized numeric semantics extracted from a `hivm::VCastOp` or scalar
/// cast description.
struct NumericCastSemantics {
  hivm::RoundMode roundMode = hivm::RoundMode::RINT;
  hivm::TypeFn castFn = hivm::TypeFn::cast_signed;
  hivm::UnsignedMode unsignedMode = hivm::UnsignedMode::SI2SI;
  bool enableSaturate = false;
  bool enableOverflow = false;
};

/// Optional dialect interface implemented by compatibility dialects (such as
/// HFusion) to decode legacy typed cast attributes into canonical HIVM enums
/// without coupling native MLIR/HIVM producers or consumers to legacy dialects.
class NumericCastAttrInterface
    : public DialectInterface::Base<NumericCastAttrInterface> {
public:
  explicit NumericCastAttrInterface(Dialect *dialect) : Base(dialect) {}
  ~NumericCastAttrInterface() override;

  virtual std::optional<hivm::RoundMode> decodeRoundMode(Attribute attr) const {
    return std::nullopt;
  }

  virtual std::optional<hivm::UnsignedMode>
  decodeUnsignedMode(Attribute attr) const {
    return std::nullopt;
  }
};

/// Extract unified numeric cast semantics from `hivm::VCastOp`.
NumericCastSemantics extractNumericCastSemantics(hivm::VCastOp op);

/// Emit rounding, clipping and bit conversions with their value semantics in
/// the IR. A target-specific floating-point conversion uses
/// hivm.hir.device_cast.
FailureOr<Value> emitNumericScalarCast(OpBuilder &builder, Location loc,
                                       Value operand, Type dstType,
                                       const NumericCastSemantics &semantics);

/// Decode a round-mode attribute. Accepts native `hivm::RoundModeAttr` and
/// delegates any foreign dialect attribute to `NumericCastAttrInterface`.
std::optional<hivm::RoundMode> decodeNumericRoundModeAttr(Attribute attr);

/// Decode an unsigned-mode attribute. Accepts native `hivm::UnsignedModeAttr`
/// and delegates any foreign dialect attribute to `NumericCastAttrInterface`.
std::optional<hivm::UnsignedMode> decodeNumericUnsignedModeAttr(Attribute attr);

/// Resolve the `round_mode` attribute on `op`.
/// Returns `std::nullopt` when the attribute is absent, the decoded mode when
/// present and supported, or `failure()` when present but unsupported.
FailureOr<std::optional<hivm::RoundMode>>
resolveNumericRoundMode(Operation *op);

/// Resolve the `unsigned_mode` (or `hivm.unsigned_mode`) attribute on `op`.
/// Returns `std::nullopt` when absent, the decoded mode when present and
/// supported, or `failure()` when present but unsupported.
FailureOr<std::optional<hivm::UnsignedMode>>
resolveNumericUnsignedMode(Operation *op);

/// Return whether `op` enables saturating cast semantics via `enable_saturate`.
bool getNumericEnableSaturate(Operation *op);

} // namespace hivm
} // namespace mlir

#endif // BISHENGIR_DIALECT_HIVM_UTILS_NUMERICCASTUTILS_H
