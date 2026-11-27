//===----------------------- SimplifyVFArgs.cpp ---------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HFusion/Transforms/Passes.h"
#include "bishengir/Transforms/Vector/VectorFunction.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

namespace mlir {
#define GEN_PASS_DEF_SIMPLIFYVFARGS
#include "bishengir/Dialect/HFusion/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;

namespace {

struct SimplifyVFArgsPass
    : public impl::SimplifyVFArgsBase<SimplifyVFArgsPass> {
  using SimplifyVFArgsBase<SimplifyVFArgsPass>::SimplifyVFArgsBase;

public:
  void runOnOperation() override;
};
} // namespace

void SimplifyVFArgsPass::runOnOperation() {
  if (failed(bishengir::vector::simplifyVectorFunctionArguments(
          getOperation(), bishengir::vector::SymbolScope::ClosedDeviceModule)))
    signalPassFailure();
}

std::unique_ptr<Pass> hfusion::createSimplifyVFArgsPass() {
  return std::make_unique<SimplifyVFArgsPass>();
}
