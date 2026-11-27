//===- HIVMGenericUnroller.cpp - HIVM generic reduction unroller pass -----===//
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

#include "bishengir/Dialect/HIVM/TransformOps/GenericUnroller.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir {
#define GEN_PASS_DEF_HIVMGENERICUNROLLER
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::hivm;

namespace {

struct HIVMGenericUnrollerPass final
    : public mlir::impl::HIVMGenericUnrollerBase<HIVMGenericUnrollerPass> {
  explicit HIVMGenericUnrollerPass(const HIVMGenericUnrollerOptions &options)
      : Base(options) {}

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    hivm::populateGenericUnrollerPatterns(patterns, onlyScalarizeTagged);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> mlir::hivm::createHIVMGenericUnrollerPass(
    const HIVMGenericUnrollerOptions &options) {
  return std::make_unique<HIVMGenericUnrollerPass>(options);
}
