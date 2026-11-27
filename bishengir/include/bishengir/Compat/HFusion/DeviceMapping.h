//===- DeviceMapping.h --- Ascend NPU compiler --------------------*- C++
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_COMPAT_HFUSION_DEVICEMAPPING_H
#define BISHENGIR_COMPAT_HFUSION_DEVICEMAPPING_H

#include "bishengir/Conversion/ToHIVM/DeviceMapping.h"

namespace bishengir::compat {
/// Extend standard device conversion with the supported legacy operations,
/// numeric attributes and their legality on the selected target. Standard
/// operation legality belongs to populateLinalgToHIVM.
void populateHFusionToHIVM(mlir::RewritePatternSet &patterns,
                           mlir::ConversionTarget &target,
                           DeviceMappingOptions options);
} // namespace bishengir::compat

namespace bishengir::compat {
/// Independently register these operation families for partial conversions.
void populateHFusionReductionPatterns(mlir::RewritePatternSet &patterns,
                                      DeviceMappingOptions options);

void populateHFusionMatmulPatternsAndLegality(mlir::RewritePatternSet &patterns,
                                              mlir::ConversionTarget &target,
                                              DeviceMappingOptions options);
} // namespace bishengir::compat

#endif // BISHENGIR_COMPAT_HFUSION_DEVICEMAPPING_H
