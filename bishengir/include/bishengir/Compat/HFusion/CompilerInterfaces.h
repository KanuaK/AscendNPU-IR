//===- CompilerInterfaces.h
//------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_COMPAT_HFUSION_COMPILERINTERFACES_H
#define BISHENGIR_COMPAT_HFUSION_COMPILERINTERFACES_H
namespace mlir {
class DialectRegistry;
}
namespace bishengir::compat {
/// Register the legacy dialect's numeric decoder and device conversion
/// patterns. The native libraries have no link dependency on the adapter.
void registerHFusionCompilerInterfaces(mlir::DialectRegistry &registry);
} // namespace bishengir::compat
#endif
