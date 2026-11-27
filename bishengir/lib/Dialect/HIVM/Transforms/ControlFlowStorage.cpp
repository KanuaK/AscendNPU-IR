//===- ControlFlowStorage.cpp - Storage across SCF edges ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/PlanMemory.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"

using namespace mlir;
using namespace mlir::hivm;

namespace {
// These buffer-form operations access their operands without returning a
// pointer or passing it to unknown code.
DestinationStyleOpInterface getBufferAccess(Operation *op) {
  if (op->getNumResults() || op->getNumRegions() ||
      !isa<HIVMStructuredOp>(op) || isa<CustomOp, CustomMacroOp>(op))
    return {};
  return dyn_cast<DestinationStyleOpInterface>(op);
}

bool isRead(OpOperand &use) {
  if (auto load = dyn_cast<memref::LoadOp>(use.getOwner()))
    return load.getMemRef() == use.get();
  auto access = getBufferAccess(use.getOwner());
  return access && access.isDpsInput(&use);
}

bool isWrite(OpOperand &use) {
  if (auto store = dyn_cast<memref::StoreOp>(use.getOwner()))
    return store.getMemRef() == use.get();
  auto access = getBufferAccess(use.getOwner());
  return access && access.getNumDpsInits() == 1 && access.isDpsInit(&use);
}

bool belongsToBranch(Value buffer, Block *arm) {
  return buffer.getDefiningOp<memref::AllocOp>() &&
         llvm::all_of(buffer.getUses(), [&](OpOperand &use) {
           Operation *owner = use.getOwner();
           return owner->getBlock() == arm && (owner == arm->getTerminator() ||
                                               isRead(use) || isWrite(use));
         });
}

// The seed may be initialized before the loop. Its old address must only
// enter the body through this single iter argument.
bool isPrivateSeed(Value seed, Operation *loop) {
  return seed.getDefiningOp<memref::AllocOp>() &&
         llvm::count(loop->getOperands(), seed) == 1 &&
         llvm::all_of(seed.getUses(), [&](OpOperand &use) {
           Operation *owner = use.getOwner();
           return owner == loop || (owner->getBlock() == loop->getBlock() &&
                                    owner->isBeforeInBlock(loop) &&
                                    (isRead(use) || isWrite(use)));
         });
}

// The replacement has a single defining write and is handed to one
// successor. Other uses, e.g. a read of the previous iteration's replacement
// before its defining write, may require the original storage.
Operation *getReplacementWrite(Value next, Operation *terminator) {
  if (!next.getDefiningOp<memref::AllocOp>() ||
      llvm::count(terminator->getOperands(), next) != 1)
    return nullptr;
  Operation *writer = nullptr;
  for (OpOperand &use : next.getUses()) {
    Operation *op = use.getOwner();
    if (op == terminator)
      continue;
    if (writer || op->getBlock() != terminator->getBlock() || !isWrite(use))
      return nullptr;
    writer = op;
  }
  return writer;
}

bool isIdentityCopy(Operation *op) {
  auto copy = dyn_cast<CopyOp>(op);
  return copy && copy.getSrc().getType() == copy.getDst().getType() &&
         !copy.getPadMode() && !copy.getPadValue() &&
         !copy.getCollapseReassociation();
}

enum class CarryUse { DeadAtWrite, NeedsPreviousValue, Escapes };

// Structured SCF regions finish before the parent operation returns.
Operation *getExecutionPoint(Operation *user, Block *body) {
  while (user->getBlock() != body) {
    user = user->getParentOp();
    if (!isa_and_nonnull<scf::IfOp, scf::ForOp, scf::WhileOp,
                         scf::ExecuteRegionOp, scf::IndexSwitchOp>(user))
      return nullptr;
  }
  return user;
}

// A select chooses a pointer. Its users determine when the pointed-to value
// dies and whether storing the next iteration may destroy it.
CarryUse classifyCarryUses(Value carry, Value next, Operation *writer,
                           bool restrictInplaceAsISA) {
  SmallVector<Value> pending{carry};
  llvm::SmallPtrSet<Operation *, 8> visited;
  bool hasView = false;
  bool readAtWrite = false;
  auto result = CarryUse::DeadAtWrite;
  while (!pending.empty()) {
    Value current = pending.pop_back_val();
    for (OpOperand &use : current.getUses()) {
      Operation *op = use.getOwner();
      Operation *point = getExecutionPoint(op, writer->getBlock());
      if (!point)
        return CarryUse::Escapes;
      if (auto select = dyn_cast<arith::SelectOp>(op)) {
        if (visited.insert(op).second)
          pending.push_back(select.getResult());
        continue;
      }
      if (auto view = dyn_cast<ViewLikeOpInterface>(op);
          view && view.getViewSource() == current && op->getNumResults() == 1) {
        hasView = true;
        if (visited.insert(op).second)
          pending.push_back(op->getResult(0));
        continue;
      }
      if (isa<memref::DimOp>(op))
        continue;
      if (!isRead(use))
        return CarryUse::Escapes;
      if (op == writer) {
        readAtWrite = true;
        if (!isIdentityCopy(op) &&
            !canReuseHIVMBuffer(op, next, current, restrictInplaceAsISA))
          result = CarryUse::NeedsPreviousValue;
      } else if (writer->isBeforeInBlock(point)) {
        result = CarryUse::NeedsPreviousValue;
      }
    }
  }
  // A view may shift its source; the target's whole-buffer in-place rule
  // alone cannot prove that a simultaneous read of that view is safe.
  return hasView && readAtWrite ? CarryUse::NeedsPreviousValue : result;
}
} // namespace

LogicalResult mlir::hivm::rotateLoopCarriedStorage(func::FuncOp func,
                                                   bool restrictInplaceAsISA) {
  IRRewriter rewriter(func.getContext());
  for (auto loop :
       llvm::make_early_inc_range(func.front().getOps<scf::ForOp>())) {
    SmallVector<Value> spareSlots, previousValues;
    for (auto [carry, seed, next] :
         llvm::zip_equal(loop.getRegionIterArgs(), loop.getInitArgs(),
                         loop.getYieldedValues())) {
      auto alloc = next.getDefiningOp<memref::AllocOp>();
      if (!alloc || alloc->getBlock() != loop.getBody() ||
          !alloc.getType().hasStaticShape() ||
          !alloc.getType().getLayout().isIdentity() ||
          !isPrivateSeed(seed, loop) || seed.getType() != alloc.getType() ||
          seed.getDefiningOp<memref::AllocOp>().getAlignment() !=
              alloc.getAlignment())
        continue;
      auto space =
          dyn_cast_or_null<AddressSpaceAttr>(alloc.getType().getMemorySpace());
      auto writer = getReplacementWrite(next, loop.getBody()->getTerminator());
      if (!space || space.getAddressSpace() != AddressSpace::UB || !writer ||
          classifyCarryUses(carry, next, writer, restrictInplaceAsISA) !=
              CarryUse::NeedsPreviousValue)
        continue;
      spareSlots.push_back(next);
      previousValues.push_back(carry);
    }
    if (spareSlots.empty())
      continue;
    // Each iteration reads the current slot and writes the spare. Exchanging
    // the two pointers at yield preserves the old value without a data copy.
    for (Value slot : spareSlots)
      rewriter.moveOpBefore(slot.getDefiningOp(), loop);
    auto rotated = loop.replaceWithAdditionalYields(
        rewriter, spareSlots, /*replaceInitOperandUsesInLoop=*/true,
        [&](OpBuilder &, Location, ArrayRef<BlockArgument>) {
          return previousValues;
        });
    if (failed(rotated))
      return loop.emitOpError("could not rotate loop-carried storage");
  }
  return success();
}

void MemPlan::addControlFlowReuse(SmallVectorImpl<ValuePair> &pairs) {
  if (planMode != MemPlanMode::LOCAL_MEM_PLAN || func_.isExternal())
    return;

  // Proofs below refer to individual allocations. Do not compose them
  // transitively, or combine one with an unrelated in-place opportunity.
  llvm::DenseSet<Value> claimed;
  for (auto [lhs, rhs] : pairs) {
    claimed.insert(lhs);
    claimed.insert(rhs);
  }
  auto add = [&](Value next, Value seed) {
    if (next == seed || next.getType() != seed.getType() ||
        next.getDefiningOp<memref::AllocOp>().getAlignment() !=
            seed.getDefiningOp<memref::AllocOp>().getAlignment() ||
        claimed.contains(next) || claimed.contains(seed))
      return;
    for (Value root : {next, seed}) {
      auto info = bufferInfos.find(root);
      if (info == bufferInfos.end() || !buffer2storageEntry.lookup(root) ||
          info->second.memoryUnique || info->second.cvMixId >= 0 ||
          info->second.bufferPoolId >= 0 || buffer2MultiNum.count(root))
        return;
    }
    for (Value root : {next, seed}) {
      claimed.insert(root);
      bufferInfos.find(root)->second.ignoreInplace = true;
    }
    pairs.emplace_back(next, seed);
  };

  auto addCarry = [&](Operation *loop, BlockArgument carry, Value seed,
                      Value next, Operation *terminator) {
    if (!isPrivateSeed(seed, loop))
      return;
    auto writer = getReplacementWrite(next, terminator);
    if (!writer)
      return;
    if (classifyCarryUses(carry, next, writer, restrictInplaceAsISA) ==
        CarryUse::DeadAtWrite)
      add(next, seed);
  };

  // A nested loop can carry a pointer across another invocation of the region.
  // The straight-line entry block has no such enclosing backedge.
  for (Operation &op : func_.front()) {
    if (auto branch = dyn_cast<scf::IfOp>(op)) {
      for (auto result : branch.getResults()) {
        unsigned i = cast<OpResult>(result).getResultNumber();
        Value onTrue = branch.thenYield().getOperand(i);
        Value onFalse = branch.elseYield().getOperand(i);
        if (belongsToBranch(onTrue, branch.thenBlock()) &&
            belongsToBranch(onFalse, branch.elseBlock()))
          add(onFalse, onTrue);
      }
    } else if (auto loop = dyn_cast<scf::ForOp>(op)) {
      for (auto [carry, seed, next] :
           llvm::zip_equal(loop.getRegionIterArgs(), loop.getInitArgs(),
                           loop.getYieldedValues()))
        addCarry(loop, carry, seed, next, loop.getBody()->getTerminator());
    } else if (auto loop = dyn_cast<scf::WhileOp>(op)) {
      auto condition = loop.getConditionOp();
      auto yield = loop.getYieldOp();
      for (auto [carry, seed, next] :
           llvm::zip_equal(loop.getRegionIterArgs(), loop.getInits(),
                           yield.getOperands())) {
        // The after block can simply forward a before-block replacement.
        if (auto arg = dyn_cast<BlockArgument>(next);
            arg && arg.getOwner() == loop.getAfterBody() && arg.hasOneUse()) {
          addCarry(loop, carry, seed, condition.getArgs()[arg.getArgNumber()],
                   condition);
        } else if (carry.use_empty()) {
          // The condition forwards a different value and the seed is dead.
          addCarry(loop, carry, seed, next, yield);
        }
      }
    }
  }
}
