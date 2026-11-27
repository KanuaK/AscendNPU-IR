//===- KernelKindPasses.h ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_DIALECT_HIVM_PIPELINES_COMMON_KERNELKINDPASSES_H
#define BISHENGIR_DIALECT_HIVM_PIPELINES_COMMON_KERNELKINDPASSES_H
namespace mlir::hivm::regbase {
/// Register which passes run on MIX, AIC and AIV, and how to recompute
/// classification after rewrites. Shared by both RegBase pipeline versions.
void registerKernelKindPassesForRegbase();
} // namespace mlir::hivm::regbase
#endif
