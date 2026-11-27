//===----- LowerMemRefExt.cpp - Lower Extended MemRef Dialect ---*- C++ -*-===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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

#include "bishengir/Conversion/LowerMemRefExt/LowerMemRefExt.h"
#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/MemRefExt/IR/MemRefExt.h"
#include "bishengir/Target/ABI/FunctionArguments.h"
#include "bishengir/Target/ABI/KernelWorkspace.h"
#include "bishengir/Transforms/Memory/StoragePlan.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/DenseMap.h"

namespace mlir {
#define GEN_PASS_DEF_LOWERMEMREFEXT
#include "bishengir/Conversion/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::hivm;

#define DEBUG_TYPE "lower-memref-ext"

namespace {
struct MemrefExtLowering : public impl::LowerMemRefExtBase<MemrefExtLowering> {
  using Base::Base;
  void runOnOperation() override;
};

using AllocOp = bishengir::memref_ext::AllocWorkspaceOp;

struct WorkspaceView {
  AllocOp alloc;
  int64_t blockBytes;
  bool registerBased;
  int64_t storageElements = 0;
  int64_t layoutOffset = 0;
  SmallVector<int64_t> strides;
};

static FailureOr<WorkspaceView> planView(AllocOp alloc, int64_t blockBytes,
                                         bool registerBased) {
  auto workspace = alloc.getWorkspaceArg();
  auto source =
      workspace ? dyn_cast<MemRefType>(workspace.getType()) : MemRefType{};
  auto result = alloc.getType();
  if (!source || source.getRank() != 1 ||
      !source.getElementType().isInteger(8) ||
      !source.getLayout().isIdentity() ||
      source.getMemorySpace() != result.getMemorySpace())
    return alloc.emitOpError(
        "expected a contiguous byte workspace in the result memory space");
  unsigned slots = alloc.getOffset().size();
  if (slots != 1 && slots != 2 && (registerBased || slots != 4))
    return alloc.emitOpError("unsupported number of workspace offsets");
  if (slots > 1) {
    auto loop = getParentLoop(alloc.getResult());
    if (!loop || !isa<scf::ForOp, scf::WhileOp>(loop.getOperation()))
      return alloc.emitOpError("rotating workspace offsets require an "
                               "enclosing scf.for or scf.while");
  }
  WorkspaceView view{alloc, blockBytes, registerBased};
  if (result.getLayout().isIdentity())
    return view;
  auto elements = bishengir::memory::getStaticStorageElements(result);
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
  auto strided = getStridesAndOffset(result, view.strides, view.layoutOffset);
#else
  auto strided = result.getStridesAndOffset(view.strides, view.layoutOffset);
#endif
  if (failed(elements) || failed(strided) ||
      ShapedType::isDynamic(view.layoutOffset) ||
      llvm::any_of(view.strides, [](int64_t stride) {
        return ShapedType::isDynamic(stride);
      }))
    return alloc.emitOpError(
        "workspace view requires a statically representable strided layout");
  view.storageElements = *elements;
  return view;
}

static Value selectWorkspaceOffset(IRRewriter &rewriter, WorkspaceView &view) {
  auto offsets = view.alloc.getOffset();
  Value selected = offsets.front();
  if (offsets.size() == 1)
    return selected;
  Location loc = view.alloc.getLoc();
  Value slot;
  {
    OpBuilder::InsertionGuard guard(rewriter);
    slot = createNestedIndexModular(rewriter, view.alloc, offsets.size());
  }
  if (view.registerBased) {
    Value odd =
        rewriter.create<arith::IndexCastOp>(loc, rewriter.getI1Type(), slot);
    return rewriter.create<arith::SelectOp>(loc, odd, offsets[1], selected);
  }
  for (unsigned i = 1; i < offsets.size(); ++i) {
    Value index = rewriter.create<arith::ConstantIndexOp>(loc, i);
    Value match = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                                 slot, index);
    selected =
        rewriter.create<arith::SelectOp>(loc, match, offsets[i], selected);
  }
  return selected;
}

static void lowerView(IRRewriter &rewriter, WorkspaceView &view) {
  auto alloc = view.alloc;
  Location loc = alloc.getLoc();
  rewriter.setInsertionPoint(alloc);
  Value local = selectWorkspaceOffset(rewriter, view);
  Value block =
      rewriter.create<hivm::GetBlockIdxOp>(loc, rewriter.getI64Type());
  Value index =
      rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), block);
  auto map = AffineMap::get(1, 1,
                            rewriter.getAffineDimExpr(0) * view.blockBytes +
                                rewriter.getAffineSymbolExpr(0));
  Value shift = rewriter.create<affine::AffineApplyOp>(
      loc, map, ValueRange{index, local});
  auto type = alloc.getType();
  if (type.getLayout().isIdentity()) {
    rewriter.replaceOpWithNewOp<memref::ViewOp>(
        alloc, type, alloc.getWorkspaceArg(), shift, alloc.getDynamicSize());
    return;
  }
  auto flat = MemRefType::get({view.storageElements}, type.getElementType(),
                              AffineMap{}, type.getMemorySpace());
  Value base = rewriter.create<memref::ViewOp>(
      loc, flat, alloc.getWorkspaceArg(), shift, ValueRange{});
  rewriter.replaceOpWithNewOp<memref::ReinterpretCastOp>(
      alloc, type, base, view.layoutOffset, type.getShape(), view.strides);
}

void MemrefExtLowering::runOnOperation() {
  ModuleOp module = getOperation();
  SmallVector<WorkspaceView> views;
  SmallVector<bishengir::abi::ArgumentRemoval> hiddenArgs;
  auto status = module.walk([&](func::FuncOp function) {
    if (function.isExternal())
      return WalkResult::advance();
    ModuleOp scope = function->getParentOfType<ModuleOp>();
    bool registerBased = hacc::utils::isRegBasedArch(scope);
    if (registerBased) {
      auto sub = hacc::utils::getBlockArgument(
          function, hacc::KernelArgType::kSubWorkspace);
      if (sub && !sub->use_empty()) {
        function.emitOpError(
            "sub-workspace must be rebound before device lowering");
        return WalkResult::interrupt();
      }
      if (sub) {
        llvm::BitVector unused(function.getNumArguments());
        unused.set(sub->getArgNumber());
        auto edit =
            bishengir::abi::planArgumentRemoval(function, std::move(unused));
        if (failed(edit))
          return WalkResult::interrupt();
        if (!*edit) {
          function.emitOpError(
              "sub-workspace argument escapes through a non-call symbol use");
          return WalkResult::interrupt();
        }
        hiddenArgs.push_back(std::move(**edit));
      }
    }
    SmallVector<AllocOp> allocations;
    function.walk([&](AllocOp alloc) {
      if (alloc->getParentOfType<func::FuncOp>() == function)
        allocations.push_back(alloc);
    });
    if (allocations.empty())
      return WalkResult::advance();
    auto owner = bishengir::abi::getWorkspaceOwner(function, registerBased);
    if (failed(owner))
      return WalkResult::interrupt();
    std::string name =
        bishengir::abi::getWorkspaceCallbackName(function, *owner);
    Operation *symbol = scope.lookupSymbol(name);
    if (!symbol &&
        !function->hasAttr(hacc::InferWorkspaceShapeFunctionAttr::name)) {
      // Historically a standalone device module could omit the binding when
      // there was exactly one Host workspace query.
      for (func::FuncOp candidate : scope.getOps<func::FuncOp>()) {
        if (hacc::utils::getHostFuncType(candidate) !=
            hacc::HostFuncType::kInferWorkspaceShapeFunction)
          continue;
        if (symbol) {
          function.emitOpError(
              "workspace callback is ambiguous for this kernel");
          return WalkResult::interrupt();
        }
        symbol = candidate;
      }
      if (!symbol)
        return WalkResult::advance();
    }
    auto callback = dyn_cast_or_null<func::FuncOp>(symbol);
    if (!callback || !hacc::utils::isHost(callback) ||
        hacc::utils::getHostFuncType(callback) !=
            hacc::HostFuncType::kInferWorkspaceShapeFunction) {
      function.emitOpError("expected a Host workspace callback named ") << name;
      return WalkResult::interrupt();
    }
    auto bytes = bishengir::abi::getStaticWorkspaceCallbackBytes(callback);
    // Dynamic graph workspace is lowered by the Host tiling pipeline.
    if (!bytes) {
      if (callback.getNumArguments() == 0 && callback.getNumResults() == 1 &&
          callback.getResultTypes()[0].isIndex() &&
          callback.getBody().hasOneBlock()) {
        auto ret = dyn_cast<func::ReturnOp>(callback.front().getTerminator());
        if (ret && ret.getNumOperands() == 1 &&
            ret.getOperand(0).getDefiningOp<arith::ConstantIndexOp>()) {
          callback.emitOpError("workspace byte count must be nonnegative");
          return WalkResult::interrupt();
        }
      }
      return WalkResult::advance();
    }
    for (auto alloc : allocations) {
      auto view = planView(alloc, *bytes, registerBased);
      if (failed(view))
        return WalkResult::interrupt();
      views.push_back(std::move(*view));
    }
    return WalkResult::advance();
  });
  if (status.wasInterrupted())
    return signalPassFailure();
  IRRewriter rewriter(&getContext());
  for (auto &view : views)
    lowerView(rewriter, view);
  for (auto &edit : hiddenArgs)
    edit.apply();
}

} // anonymous namespace

std::unique_ptr<Pass> mlir::createMemrefExtLoweringPass() {
  return std::make_unique<MemrefExtLowering>();
}
