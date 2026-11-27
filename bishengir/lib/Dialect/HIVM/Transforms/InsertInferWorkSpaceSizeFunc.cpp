//===----------------- InsertInferWorkSpaceSizeFunc.cpp -------------------===//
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
#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/MemRefExt/IR/MemRefExt.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "bishengir/Target/ABI/KernelWorkspace.h"
#include "bishengir/Target/ABI/Workspace.h"
#include "bishengir/Transforms/Memory/StoragePlan.h"
#include "llvm/ADT/MapVector.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/CheckedArithmetic.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/LogicalResult.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <utility>

#define DEBUG_TYPE "hivm-insert-infer-workspace-size-func"

namespace mlir {
#define GEN_PASS_DEF_INSERTINFERWORKSPACESIZEFUNC
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::hivm;

namespace {
SmallVector<Operation *> collectAllocWorkspaceOp(func::FuncOp funcOp) {
  SmallVector<Operation *> candidate;
  funcOp.walk([&](bishengir::memref_ext::AllocWorkspaceOp op) {
    if (op->getParentOfType<func::FuncOp>() == funcOp)
      candidate.push_back(op);
  });

  return candidate;
}

/// A rotated buffer occupies the highest slot end in the common byte arena.
FailureOr<int64_t>
workspaceAllocationEnd(bishengir::memref_ext::AllocWorkspaceOp allocWorkspaceOp,
                       bool isMemBasedArch) {
  Operation *op = allocWorkspaceOp.getOperation();
  size_t offsetSize = allocWorkspaceOp.getOffset().size();
  bool validOffsetSize =
      offsetSize > 0 &&
      (offsetSize <= 2 || (isMemBasedArch && offsetSize == 4));
  if (!validOffsetSize)
    return op->emitOpError(
        "unsupported offset slot count for `AllocWorkspaceOp`");

  std::optional<SmallVector<int64_t>> offsets = getConstantIntValues(
      SmallVector<OpFoldResult>{allocWorkspaceOp.getOffset()});
  if (!offsets.has_value())
    return op->emitOpError("just support `AllocWorkspaceOp` with "
                           "static offset");

  MemRefType curType = allocWorkspaceOp.getType();
  if (!curType.hasStaticShape())
    return op->emitOpError("just support `AllocWorkspaceOp` with static "
                           "shape result");
  if (!curType.getElementType().isIntOrFloat())
    return op->emitOpError("just support `AllocWorkspaceOp` with integer or "
                           "floating-point element type");

  auto elements = bishengir::memory::getStaticStorageElements(curType);
  if (failed(elements))
    return op->emitOpError("cannot determine static workspace layout extent");
  auto curLength = bishengir::memory::getContiguousStorageBytes(
      {*elements}, curType.getElementTypeBitWidth());
  if (failed(curLength))
    return op->emitOpError("failed to compute static workspace byte size");

  auto curEnd = bishengir::abi::getWorkspaceAllocationEnd(*offsets, *curLength);
  if (failed(curEnd))
    return op->emitOpError(
        "invalid workspace offset or workspace size overflow");
  return *curEnd;
}

func::FuncOp insertInferWorkspaceSizeFuncImpl(func::FuncOp funcOp,
                                              int64_t workspaceByte,
                                              StringRef funcName) {
  OpBuilder builder(funcOp.getContext());
  builder.setInsertionPoint(funcOp);

  FunctionType funcType = FunctionType::get(
      funcOp.getContext(),
      /*input*/ TypeRange{}, /*result*/ TypeRange{builder.getIndexType()});
  auto func =
      builder.create<func::FuncOp>(funcOp.getLoc(),
                                   /*name*/ funcName, /*type*/ funcType);
  Block *entryBlock = func.addEntryBlock();
  builder.setInsertionPointToStart(entryBlock);

  auto byteVal =
      builder.create<arith::ConstantIndexOp>(funcOp.getLoc(), workspaceByte);
  builder.create<func::ReturnOp>(funcOp.getLoc(),
                                 ValueRange{byteVal.getResult()});
  return func;
}

using WorkspaceAlloc = bishengir::memref_ext::AllocWorkspaceOp;

struct KernelWorkspace {
  func::FuncOp function;
  BlockArgument workspace;
  SmallVector<WorkspaceAlloc, 2> privateAllocs;
  int64_t directEnd = 0;
  int64_t privateEnd = 0;
  int64_t privateBase = 0;
};

struct WorkspaceCallback {
  StringAttr name;
  func::FuncOp firstKernel;
  func::FuncOp existing;
  int64_t size = 0;
  // Distinct launch entries sharing a callback are alternative implementations.
  // The split halves within an entry can execute concurrently.
  std::map<std::string, SmallVector<KernelWorkspace, 2>> entries;
};

static FailureOr<KernelWorkspace> collectWorkspace(func::FuncOp function,
                                                   ArrayRef<Operation *> allocs,
                                                   bool memBased,
                                                   bool regBased) {
  KernelWorkspace result;
  result.function = function;
  std::optional<BlockArgument> subWorkspace;
  if (regBased)
    subWorkspace = hacc::utils::getBlockArgument(
        function, hacc::KernelArgType::kSubWorkspace);
  if (subWorkspace) {
    auto workspace = hacc::utils::getBlockArgument(
        function, hacc::KernelArgType::kWorkspace);
    if (!workspace)
      return function.emitOpError(
          "missing workspace argument when accumulating sub-workspace");
    result.workspace = *workspace;
    for (Operation *user : subWorkspace->getUsers()) {
      auto alloc = dyn_cast<WorkspaceAlloc>(user);
      if (!alloc || alloc.getWorkspaceArg() != *subWorkspace)
        return user->emitOpError(
            "Workspace argument is not used by AllocWorkspaceOp");
    }
  }

  for (Operation *op : allocs) {
    auto alloc = cast<WorkspaceAlloc>(op);
    auto end = workspaceAllocationEnd(alloc, memBased);
    if (failed(end))
      return failure();
    if (subWorkspace && alloc.getWorkspaceArg() == *subWorkspace) {
      result.privateAllocs.push_back(alloc);
      result.privateEnd = std::max(result.privateEnd, *end);
    } else {
      result.directEnd = std::max(result.directEnd, *end);
    }
  }
  return result;
}

static LogicalResult planWorkspace(WorkspaceCallback &group) {
  int64_t existingSize = 0;
  if (Operation *symbol =
          SymbolTable::lookupNearestSymbolFrom(group.firstKernel, group.name)) {
    group.existing = dyn_cast<func::FuncOp>(symbol);
    if (!group.existing)
      return symbol->emitOpError(
          "WorkspaceShapeFunction symbol is not a func.func");
    auto bytes =
        bishengir::abi::getStaticWorkspaceCallbackBytes(group.existing);
    if (!bytes)
      return group.existing.emitOpError(
          "WorkspaceShapeFunction does not have static shape; expected a Host "
          "() -> index callback returning a nonnegative constant");
    existingSize = *bytes;
  }
  group.size = existingSize;
  for (auto &[entry, kernels] : group.entries) {
    int64_t cursor = existingSize;
    for (const KernelWorkspace &kernel : kernels)
      cursor = std::max(cursor, kernel.directEnd);
    llvm::sort(kernels,
               [](const KernelWorkspace &lhs, const KernelWorkspace &rhs) {
                 return SymbolTable::getSymbolName(lhs.function).getValue() <
                        SymbolTable::getSymbolName(rhs.function).getValue();
               });
    for (KernelWorkspace &kernel : kernels) {
      kernel.privateBase = cursor;
      auto end = llvm::checkedAdd(cursor, kernel.privateEnd);
      if (!end)
        return kernel.function.emitOpError(
            "accumulated workspace size overflow");
      for (auto alloc : kernel.privateAllocs) {
        for (Value value : alloc.getOffset()) {
          auto offset = getConstantIntValue(value);
          if (!offset || !llvm::checkedAdd(cursor, *offset))
            return alloc.emitOpError("shifted sub-workspace offset overflow");
        }
      }
      cursor = *end;
    }
    group.size = std::max(group.size, cursor);
  }
  return success();
}

static void publishWorkspace(WorkspaceCallback &group) {
  if (!group.existing) {
    auto callback = insertInferWorkspaceSizeFuncImpl(
        group.firstKernel, group.size, group.name.getValue());
    hacc::utils::setHost(callback);
    hacc::utils::setHostFuncType(
        callback, hacc::HostFuncType::kInferWorkspaceShapeFunction);
  } else {
    auto ret =
        cast<func::ReturnOp>(group.existing.getBody().front().getTerminator());
    auto oldSize = ret.getOperand(0).getDefiningOp<arith::ConstantIndexOp>();
    if (oldSize.value() != group.size) {
      OpBuilder builder(ret);
      ret.setOperand(
          0, builder.create<arith::ConstantIndexOp>(ret.getLoc(), group.size));
      if (oldSize->use_empty())
        oldSize.erase();
    }
  }
  for (auto &[entry, kernels] : group.entries) {
    for (KernelWorkspace &kernel : kernels) {
      for (auto alloc : kernel.privateAllocs) {
        OpBuilder builder(alloc);
        SmallVector<Value> offsets;
        for (Value value : alloc.getOffset())
          offsets.push_back(builder.create<arith::ConstantIndexOp>(
              value.getLoc(),
              kernel.privateBase + *getConstantIntValue(value)));
        alloc.getOffsetMutable().assign(offsets);
        alloc.getWorkspaceArgMutable().assign(kernel.workspace);
      }
    }
  }
}

} // anonymous namespace

class InsertInferWorkSpaceSizeFuncPass
    : public impl::InsertInferWorkSpaceSizeFuncBase<
          InsertInferWorkSpaceSizeFuncPass> {
public:
  using InsertInferWorkSpaceSizeFuncBase<
      InsertInferWorkSpaceSizeFuncPass>::InsertInferWorkSpaceSizeFuncBase;
  void runOnOperation() override;
};

void InsertInferWorkSpaceSizeFuncPass::runOnOperation() {
  ModuleOp module = getOperation();
  llvm::MapVector<std::pair<Operation *, StringAttr>, WorkspaceCallback> groups;
  auto status = module.walk([&](func::FuncOp function) {
    auto scope = function->getParentOfType<ModuleOp>();
    bool memBased = hacc::utils::isMemBasedArch(scope);
    bool regBased = hacc::utils::isRegBasedArch(scope);
    auto allocs = collectAllocWorkspaceOp(function);
    if (allocs.empty())
      return WalkResult::advance();
    auto owner = bishengir::abi::getWorkspaceOwner(function, regBased);
    if (failed(owner))
      return WalkResult::interrupt();
    auto kernel = collectWorkspace(function, allocs, memBased, regBased);
    if (failed(kernel))
      return WalkResult::interrupt();
    auto name = StringAttr::get(
        module.getContext(),
        bishengir::abi::getWorkspaceCallbackName(function, *owner));
    auto &group = groups[{scope.getOperation(), name}];
    if (!group.firstKernel) {
      group.firstKernel = function;
      group.name = name;
    }
    group.entries[owner->str()].push_back(std::move(*kernel));
    return WalkResult::advance();
  });
  if (status.wasInterrupted())
    return signalPassFailure();
  for (auto &item : groups)
    if (failed(planWorkspace(item.second)))
      return signalPassFailure();
  for (auto &item : groups)
    publishWorkspace(item.second);
}

std::unique_ptr<Pass> mlir::hivm::createInsertInferWorkSpaceSizeFuncPass() {
  return std::make_unique<InsertInferWorkSpaceSizeFuncPass>();
}
