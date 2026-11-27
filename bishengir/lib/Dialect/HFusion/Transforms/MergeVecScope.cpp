//===----------------------- MergeVecScopePass.cpp ------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HFusion/Transforms/Passes.h"
#include "bishengir/Transforms/Vector/VectorFunction.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;
namespace mlir {
#define GEN_PASS_DEF_MERGEVECSCOPE
#include "bishengir/Dialect/HFusion/Transforms/Passes.h.inc"
} // namespace mlir
namespace {
struct MergeVecScopePass : impl::MergeVecScopeBase<MergeVecScopePass> {
  using Base::Base;
  void runOnOperation() override {
    bishengir::vector::FusionOptions options{
        mergeLevel, mergeVFNumLimit,
        [](Operation *op) {
          return isa<hfusion::LoadOp, hfusion::StoreOp, hfusion::IndirectLoadOp,
                     hfusion::IndirectStoreOp, hfusion::StrideLoadOp,
                     hfusion::StrideStoreOp>(op);
        },
        bishengir::vector::SymbolScope::ClosedDeviceModule};
    if (failed(
            bishengir::vector::mergeVectorFunctions(getOperation(), options)))
      signalPassFailure();
  }
};
} // namespace
std::unique_ptr<Pass>
hfusion::createMergeVecScopePass(const MergeVecScopeOptions &options) {
  return std::make_unique<MergeVecScopePass>(options);
}
