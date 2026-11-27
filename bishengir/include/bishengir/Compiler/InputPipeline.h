//===- InputPipeline.h ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_COMPILER_INPUTPIPELINE_H
#define BISHENGIR_COMPILER_INPUTPIPELINE_H

#include "llvm/ADT/STLFunctionalExtras.h"
#include <memory>
namespace mlir {
class ModuleOp;
class OpPassManager;
class Pass;
} // namespace mlir
namespace bishengir::compiler {
/// True for pre-tiled adapter IR whose remaining tensor operations are covered
/// by the standard frontend. A custom call or legacy op needs its importer.
bool canImportStandardKernel(mlir::ModuleOp module);
/// Install a frontend in the ordinary compiler entry point. The supplied
/// compatibility pipeline owns legacy calls, graph formation and graph tiling.
void addInputPipeline(
    mlir::OpPassManager &pm, bool preTiled,
    llvm::function_ref<void(mlir::OpPassManager &)> addCompatibility,
    bool disableFFTS = false);
/// Freestanding entry point for inputs in the standard pre-tiled contract.
std::unique_ptr<mlir::Pass>
createImportStandardKernelPass(bool disableFFTS = false);
} // namespace bishengir::compiler
#endif
