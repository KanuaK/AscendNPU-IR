//===- DeviceMapping.h --- Ascend NPU compiler --------------------*- C++
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_CONVERSION_TOHIVM_DEVICEMAPPING_H
#define BISHENGIR_CONVERSION_TOHIVM_DEVICEMAPPING_H

#include "llvm/Support/LogicalResult.h"
#include <memory>

namespace mlir {
class Operation;
class Pass;
class ConversionTarget;
class RewritePatternSet;
} // namespace mlir

namespace bishengir {
enum class MatmulMapping { CoreOp, MacroInstruction };

struct DeviceMappingOptions {
  MatmulMapping matmul = MatmulMapping::CoreOp;
  bool registerBased = false;
};

/// Add the rewrites and legality for structured standard Linalg operations,
/// including elementwise, reduction and matrix operations. The caller owns
/// the conversion target so that a mixed module can be converted in one
/// transaction with additional input-specific patterns. Only this function
/// assigns legality to Linalg operations. Patterns own their target options.
void populateLinalgToHIVM(mlir::RewritePatternSet &patterns,
                          mlir::ConversionTarget &target,
                          DeviceMappingOptions options);
/// Compiler options shared by the standalone and legacy entry points.
struct DeviceConversionOptions {
  MatmulMapping matmul = MatmulMapping::CoreOp;
  bool enableUbufSaving = false;
  bool disableSizeAlignForCast = false;
};
using AddInputPatterns = void (*)(mlir::RewritePatternSet &,
                                  mlir::ConversionTarget &,
                                  DeviceMappingOptions);
/// Find the first legacy operation, type, or attribute in a conversion unit.
/// A null result means the native device mapper can own this input.
mlir::Operation *findHFusionInput(mlir::Operation *root);
/// Extend the native conversion only when importing another input dialect.
llvm::LogicalResult lowerToDevice(mlir::Operation *root,
                                  DeviceConversionOptions options,
                                  AddInputPatterns addInputPatterns = nullptr);
std::unique_ptr<mlir::Pass>
createStandardToHIVMPass(DeviceConversionOptions options = {});
/// Select the input patterns from the actual IR. The compiler supplies the
/// compatibility extension at its integration boundary.
std::unique_ptr<mlir::Pass>
createMapToDevicePass(DeviceConversionOptions options,
                      AddInputPatterns compatibility);
} // namespace bishengir

namespace bishengir::to_hivm {
/// Independently register these operation families for partial conversions.
void populateLinalgReductionPatterns(mlir::RewritePatternSet &patterns,
                                     DeviceMappingOptions options);

void populateLinalgMatmulPatterns(mlir::RewritePatternSet &patterns,
                                  DeviceMappingOptions options);
} // namespace bishengir::to_hivm

#endif // BISHENGIR_CONVERSION_TOHIVM_DEVICEMAPPING_H
