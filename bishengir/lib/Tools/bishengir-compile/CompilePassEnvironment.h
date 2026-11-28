//===- CompilePassEnvironment.h
//------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_LIB_TOOLS_COMPILE_PASS_ENVIRONMENT_H
#define BISHENGIR_LIB_TOOLS_COMPILE_PASS_ENVIRONMENT_H

namespace mlir {
class DialectRegistry;
class MLIRContext;
} // namespace mlir

namespace bishengir {
class BiShengIRCompileMainConfig;
void registerCompileResultDialects(mlir::DialectRegistry &registry);
void prepareEmbeddedCompiler(mlir::MLIRContext &context,
                             BiShengIRCompileMainConfig &config);
} // namespace bishengir

#endif // BISHENGIR_LIB_TOOLS_COMPILE_PASS_ENVIRONMENT_H
