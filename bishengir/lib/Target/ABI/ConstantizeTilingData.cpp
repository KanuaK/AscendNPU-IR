//===- ConstantizeTilingData.cpp -- Optimize cst tiling data -----*- C++-*-===//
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
//
// This file implements logic to optimize tiling data that are compile-time
// constants.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "bishengir/Target/ABI/Tiling.h"
#include "bishengir/Target/ABI/TilingCallSites.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "hfusion-constantize-tiling-data"
#define LDBG(X) LLVM_DEBUG(llvm::dbgs() << X << "\n")

using namespace mlir;

namespace bishengir::abi {

#define GEN_PASS_DEF_CONSTANTIZETILINGDATA
#include "bishengir/Target/ABI/Passes.h.inc"

namespace {

static Value cloneArithConstant(OpBuilder &builder, Operation *constOp,
                                Type targetType) {
  // Clone the constant op
  auto clonedConstOp = cast<arith::ConstantOp>(builder.clone(*constOp));
  auto constReplacement = clonedConstOp->getResult(0);
  return convertScalarToDtype(builder, constReplacement.getLoc(),
                              constReplacement, targetType,
                              /*isUnsignedCast=*/true);
}

class ConstantizeTilingDataPass
    : public impl::ConstantizeTilingDataBase<ConstantizeTilingDataPass> {
  void getDependentDialects(DialectRegistry &registry) const override {
    ConstantizeTilingDataBase::getDependentDialects(registry);
    registry.insert<hacc::HACCDialect>();
    hacc::func_ext::registerHACCDialectExtension(registry);
  }

  void runOnOperation() final {
    ModuleOp mod = getOperation();
    llvm::StringMap<SmallVector<func::FuncOp>> tilingFuncNameToDeviceFunc;
    mod.walk([&](func::FuncOp func) {
      if (auto attr = func->getAttrOfType<hacc::TilingFunctionAttr>(
              hacc::TilingFunctionAttr::name))
        tilingFuncNameToDeviceFunc[attr.getFuncNameStr()].push_back(func);
    });

    for (auto &[calcFuncName, devFuncs] : tilingFuncNameToDeviceFunc) {
      // Each tiling function numbers its own results and owns its call graph.
      op2DeadValues_.clear();
      callSitesToModify_.clear();
      callersToModify_.clear();
      tilingFuncDeadResults_.clear();
      tilingFuncReturnIdxToConstantOp_.clear();
      func2TilingDataInfo_.clear();
      auto calcFunc = mod.lookupSymbol<func::FuncOp>(calcFuncName);
      if (!calcFunc) {
        mod.emitError("Corresponding calcFunc not found: ") << calcFuncName;
        return signalPassFailure();
      }
      if (failed(tiling::deviceFuncsMatchTilingFunc(devFuncs, calcFunc)))
        return signalPassFailure();

      if (failed(propagateConstantTiling(calcFunc, devFuncs)))
        return signalPassFailure();

      if (tilingFuncDeadResults_.none())
        continue;
      if (failed(collectDeadValues(calcFunc, devFuncs)))
        return signalPassFailure();

      if (failed(removeDeadValues(calcFunc)))
        return signalPassFailure();
    }
  }

private:
  /// Propagate constant tiling data to device function.
  ///
  /// Input:
  /// ```mlir
  ///    func.func @tiling_calc(...) {
  ///      ...
  ///      return %cst0, %dyn, %cst1 : i64, i64, i64
  ///    }
  ///
  ///    func.func @user(%arg0 : i64 {hacc.tiling_data}, ...)
  ///    attributes {hacc.tiling_func = "tiling_calc"} {
  ///      some_use(%arg0)
  ///      ...
  ///    }
  /// ```
  ///
  /// Output:
  /// ```mlir
  ///    func.func @tiling_calc(...) {
  ///      ...
  ///      return %cst0, %dyn, %cst1 : i64, i64, i64
  ///    }
  ///
  ///    func.func @user(%arg0 : i64 {hacc.tiling_data}, ...)
  ///    attributes {hacc.tiling_func = "tiling_calc"} {
  ///      %cloned_cst0 = ...
  ///      some_use(%cloned_cst0)
  ///      ...
  ///    }
  /// ```
  LogicalResult
  propagateConstantTiling(func::FuncOp &calcFunc,
                          SmallVector<func::FuncOp> &deviceFuncs) {
    auto returnOp = mlir::utils::getAssumedUniqueReturnOp(calcFunc);
    if (!returnOp)
      return calcFunc.emitOpError(
          "expected a single return in the tiling function");
    tilingFuncReturnIdxToConstantOp_.clear();
    tilingFuncDeadResults_ = BitVector(returnOp.getNumOperands(), false);
    // Extract the constant return value
    std::optional<int> constantTilingKeyIdx = std::nullopt;
    for (auto [idx, returnVal] : llvm::enumerate(returnOp.getOperands())) {
      auto constOp = returnVal.getDefiningOp<arith::ConstantOp>();
      if (!constOp)
        continue;

      auto maybeResultTypeAttr =
          calcFunc.getResultAttrOfType<hacc::KernelArgTypeAttr>(
              idx, hacc::KernelArgTypeAttr::name);
      if (maybeResultTypeAttr &&
          maybeResultTypeAttr.getArgType() == hacc::KernelArgType::kTilingKey)
        constantTilingKeyIdx = idx;

      LDBG("Tiling function's return is arith const op");
      tilingFuncReturnIdxToConstantOp_.insert({idx, constOp});
      tilingFuncDeadResults_.set(idx);
    }

    // If we cannot constantize all tiling data at once, and the tiling key
    // happens to be a constant, we need to keep the constant tiling key because
    // there is still going to be a tiling function and we have the constraint
    // that every tiling function returns a tiling key
    if (!tilingFuncDeadResults_.all() && constantTilingKeyIdx.has_value()) {
      tilingFuncDeadResults_.flip(*constantTilingKeyIdx);
      tilingFuncReturnIdxToConstantOp_.erase(*constantTilingKeyIdx);
    }

    for (auto deviceFunc : deviceFuncs) {
      if (deviceFunc.isExternal())
        return deviceFunc.emitOpError(
            "expected a definition to specialize device tiling arguments");
      LDBG("Processing device func:\n" << *deviceFunc);
      // Extract the tiling data index
      SmallVector<int> tilingDataDeviceIndex;
      for (auto [deviceIdx, arg] : llvm::enumerate(deviceFunc.getArguments())) {
        if (hacc::utils::isTilingArg(deviceFunc, deviceIdx))
          tilingDataDeviceIndex.push_back(deviceIdx);
      }
      assert(tilingDataDeviceIndex.size() == returnOp.getNumOperands());
      OpBuilder builder(&deviceFunc.getBody().front().front());

      // For each of device function clone all the constants
      for (auto [idx, constOp] : tilingFuncReturnIdxToConstantOp_) {
        auto replacementTarget =
            deviceFunc.getArgument(tilingDataDeviceIndex[idx]);
        auto constReplacement =
            cloneArithConstant(builder, constOp, replacementTarget.getType());
        // Replace uses of the corresponding argument in the device function
        replacementTarget.replaceAllUsesWith(constReplacement);
      }
      LDBG("Successfully modified device func:\n" << *deviceFunc);
    }

    return success();
  }

  LogicalResult collectDeadValues(func::FuncOp &calcFunc,
                                  SmallVector<func::FuncOp> &deviceFuncs) {
    // Dead indices is in terms of the tiling data
    BitVector deadTilingIndices = tilingFuncDeadResults_;
    for (auto deviceFunc : deviceFuncs) {
      // Currently, we assume that for device functions sharing the same
      // tiling function, the order of tiling data argument is exactly the same.
      LDBG(
          "calc func: " << calcFunc.getSymName() << " dead tiling indicies: "
                        << mlir::utils::debugger::to_string(deadTilingIndices));
      if (failed(collectDeadValuesImpl(deviceFunc, deadTilingIndices)))
        return failure();
    }
    return success();
  }

  /// Collect dead operands/values related to the target device function.
  ///
  /// This function will find all callee of the device function, and recursively
  /// look up the callers, and record all dead operands/values along the way.
  ///
  /// ```mlir
  ///    func.func @deviceFunc(%arg0 : i64 {hacc.tiling_data}, ...)
  ///      <- dead argument indices = [1, 0, ...]
  ///
  ///    func.caller @caller(..., %arg3: i64 {hacc.tiling_data}) {
  ///      <- dead argument indices = [0, 0, 0, 1, ...]
  ///
  ///      func.call @deviceFunc(%arg3, ...)
  ///        <- dead operand indices = [1, 0, ...]
  ///    }
  /// ```
  LogicalResult collectDeadValuesImpl(func::FuncOp &deviceFunc,
                                      const BitVector &deadTilingIndices) {
    // Map dead tiling indices to the function argument indices in device
    // function
    BitVector deadIndicesInDeviceFunc =
        generateEraseIndicesForDeviceFunc(deviceFunc, deadTilingIndices);
    LDBG("device func: " << deviceFunc.getSymName() << " dead arg indicies: "
                         << mlir::utils::debugger::to_string(
                                deadIndicesInDeviceFunc));
    recordErasedIndices(deviceFunc, deadIndicesInDeviceFunc);

    // Carry a separate removal mask on each call edge. Two wrappers can
    // forward the same tiling value at different argument positions.
    SmallVector<std::pair<func::FuncOp, BitVector>> pending;
    pending.emplace_back(deviceFunc, deadIndicesInDeviceFunc);
    DenseMap<Operation *, BitVector> propagated;
    while (!pending.empty()) {
      auto [callee, changed] = pending.pop_back_val();
      BitVector &seen =
          propagated.try_emplace(callee, changed.size(), false).first->second;
      changed.reset(seen);
      if (changed.none())
        continue;
      seen |= changed;
      DenseMap<func::FuncOp, tiling::CallerInfo> callers;
      if (failed(tiling::getCallerInfo(callee, getOperation(), callers)))
        return failure();
      for (auto &[caller, uses] : callers) {
        BitVector forwarded(caller.getNumArguments());
        for (func::CallOp call : uses.callSites) {
          recordErasedIndices(call, changed);
          auto positions =
              generateEraseIndicesForFunctionCaller(caller, call, changed);
          if (failed(positions))
            return failure();
          forwarded |= *positions;
        }
        if (forwarded.any()) {
          recordErasedIndices(caller, forwarded);
          pending.emplace_back(caller, std::move(forwarded));
        }
      }
    }

    return success();
  }

  /// Remove dead operands/values related to the current device function being
  /// processed.
  LogicalResult removeDeadValues(func::FuncOp &calcFunc) {
    for (func::CallOp callSite : callSitesToModify_) {
      IRRewriter builder(callSite->getContext());
      auto deadIndices = op2DeadValues_.at(callSite);
      SmallVector<Value> newOperands;
      for (auto [idx, operand] : llvm::enumerate(callSite.getOperands())) {
        if (deadIndices.test(idx))
          continue;
        newOperands.push_back(operand);
      }
      builder.setInsertionPoint(callSite);
      builder.replaceOpWithNewOp<func::CallOp>(callSite, callSite.getCallee(),
                                               callSite->getResultTypes(),
                                               newOperands);
    }
    if (failed(removeCallerDeadValues()))
      return failure();

    if (failed(removeTilingFuncDeadValues(calcFunc)))
      return failure();

    return success();
  }

  /// Remove dead function arguments of the callers of device functions.
  LogicalResult removeCallerDeadValues() {
    for (func::FuncOp caller : callersToModify_) {
      OpBuilder builder(caller);
      builder.setInsertionPointToStart(&caller.getFunctionBody().front());
      BitVector argumentsToErase = op2DeadValues_.at(caller);
      FuncArgIdx2TilingIdx callerInfo =
          func2TilingDataInfo_.at(caller.getSymName());
      // block arguments should have no users after modifying the call sites,
      // but if it's still in use, we need to propagate the constants.
      for (auto &ba : caller.getArguments()) {
        if (ba.use_empty())
          continue;
        auto argIdx = ba.getArgNumber();
        // if it's not a argument that we're deleting, continue
        if (!argumentsToErase.test(argIdx))
          continue;
        // if caller info doesn't record this argument as being constant,
        // report error
        if (!callerInfo.contains(argIdx)) {
          return caller.emitError()
                 << "Argument #" << argIdx
                 << " is not a constant tiling data but is set to be erased!";
        }
        auto tilingReturnIdx = callerInfo.at(argIdx);
        if (!tilingFuncReturnIdxToConstantOp_.contains(tilingReturnIdx)) {
          return caller.emitError()
                 << "Argument #" << argIdx << " is said to be Return value #"
                 << tilingReturnIdx
                 << " in the tiling function but the actual result is not "
                    "constant!";
        }
        // insert constant and replace all use
        auto *constOp = tilingFuncReturnIdxToConstantOp_.at(tilingReturnIdx);
        auto constReplacement =
            cloneArithConstant(builder, constOp, ba.getType());
        ba.replaceAllUsesWith(constReplacement);
      }
      caller.eraseArguments(argumentsToErase);
    }
    return success();
  }

  /// Remove dead return values in tiling func and modify all call sites.
  LogicalResult removeTilingFuncDeadValues(func::FuncOp &tilingFunc) {
    auto returnOp = mlir::utils::getAssumedUniqueReturnOp(tilingFunc);
    SmallVector<Value> keptValues;
    for (auto [i, value] : llvm::enumerate(returnOp.getOperands()))
      if (!tilingFuncDeadResults_.test(i))
        keptValues.push_back(value);
    returnOp->setOperands(keptValues);
    tilingFunc.eraseResults(tilingFuncDeadResults_);

    getOperation().walk([&](func::CallOp call) {
      if (SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
              call, call.getCalleeAttr()) != tilingFunc)
        return;
      OpBuilder builder(call);
      auto newCall = builder.create<func::CallOp>(call.getLoc(), tilingFunc,
                                                  call.getOperands());
      newCall->setDiscardableAttrs(
          call->getDiscardableAttrDictionary().getValue());
      unsigned nextResult = 0;
      for (auto [index, result] : llvm::enumerate(call.getResults())) {
        if (!tilingFuncDeadResults_.test(index)) {
          result.replaceAllUsesWith(newCall.getResult(nextResult++));
        } else if (!result.use_empty()) {
          // Host code can consume a tiling result independently of the kernel
          // call.
          Value replacement = cloneArithConstant(
              builder, tilingFuncReturnIdxToConstantOp_.at(index),
              result.getType());
          result.replaceAllUsesWith(replacement);
        }
      }
      call.erase();
    });
    return success();
  }

  void recordErasedIndices(Operation *op, const BitVector &erasedIndices) {
    if (auto call = dyn_cast<func::CallOp>(op)) {
      callSitesToModify_.insert(call);
    } else {
      auto func = cast<func::FuncOp>(op);
      callersToModify_.insert(func);
    }
    if (!op2DeadValues_.contains(op)) {
      op2DeadValues_.insert({op, erasedIndices});
      return;
    }
    // union dead value indices
    op2DeadValues_[op] |= erasedIndices;
  }

  /// Get the dead argument indices for device function.
  ///
  /// For example, tiling func is:
  /// ```mlir
  ///    func.func @tiling_calc(...) {
  ///      ...
  ///      return %cst0, %dyn, %cst1 : i64, i64, i64
  ///    }
  /// ```
  /// The dead (a.k.a constantized) tiling data indicies, represented using a
  /// bit vector, is [1, 0, 1]
  ///
  /// We assume that the tiling arguments in device function's input arguments
  /// has the exact same order as the return values of the tiling function.
  ///
  /// For example:
  /// ```mlir
  /// func.func @deviceFunc(%arg0 : tensor<f32>,
  ///                       %arg1: tensor<f32>,
  ///                       %arg2 : i64 {hacc.tiling_data}, ...)
  /// ```
  ///
  /// Then, in terms of the device function, the arguments to erase, represented
  /// using a bit vector, is [0, 0, 1, 0, 1, ...].
  BitVector
  generateEraseIndicesForDeviceFunc(func::FuncOp deviceFunc,
                                    const BitVector &deadTilingIndices) {
    int tilingIndex = 0;
    FuncArgIdx2TilingIdx deviceFuncInfo;
    BitVector erasedIndices(deviceFunc.getNumArguments(), false);
    for (auto [idx, arg] : llvm::enumerate(deviceFunc.getArguments())) {
      if (hacc::utils::isTilingArg(deviceFunc, idx)) {
        if (deadTilingIndices.test(tilingIndex)) {
          erasedIndices.set(idx);
          LDBG("idx - tilingIndex: " << idx << " " << tilingIndex);
          deviceFuncInfo.insert({idx, tilingIndex});
        }
        tilingIndex++;
      }
    }
    auto deviceFuncName = deviceFunc.getSymName();
    LDBG("Recoreded tiling data info for: " << deviceFuncName);
    func2TilingDataInfo_.insert({deviceFuncName, deviceFuncInfo});
    return erasedIndices;
  }

  /// Get the dead operand indices for functions calling the device function.
  ///
  /// For example, say that the device function's arguments to erase,
  /// represented using a bit vector, is [0, 0, 1, 0, 1, ...].
  ///
  /// ```mlir
  ///    func.caller @caller(%arg0, %arg1, %arg2, %arg3) {
  ///      func.call @deviceFunc(%arg0, %arg1, %arg3, ...)
  ///        <- dead operand indices =  [0, 0, 1, 0, 1, ...]
  ///    }
  /// ```
  ///
  /// Then, for the caller, the argument index to erase, represented using a bit
  /// vector, is [0, 0, 0, 1, 0, ...].
  FailureOr<BitVector> generateEraseIndicesForFunctionCaller(
      func::FuncOp caller, func::CallOp callSite,
      const BitVector &deadTilingIndicesInCallSite) {
    // get callee's mapping from input argument to tiling
    FuncArgIdx2TilingIdx calleeInfo =
        func2TilingDataInfo_.at(callSite.getCallee());

    auto &callerInfo = func2TilingDataInfo_[caller.getSymName()];
    BitVector deadIndicesInCaller(caller.getNumArguments());
    for (auto [idx, operand] : llvm::enumerate(callSite.getArgOperands())) {
      auto arg = dyn_cast<BlockArgument>(operand);
      if (!arg || arg.getOwner() != &caller.front() ||
          !deadTilingIndicesInCallSite.test(idx))
        continue;
      auto slot = calleeInfo.find(idx);
      if (slot == calleeInfo.end())
        return callSite.emitOpError("missing tiling slot for removed operand ")
               << idx;
      unsigned position = arg.getArgNumber();
      // An ordinary Host argument can also be used for unrelated arithmetic.
      // An isolated forwarded argument is dead once the call operand is gone.
      // Only an explicitly marked tiling argument can specialize other uses.
      if (!hacc::utils::isTilingArg(caller, position) &&
          !llvm::all_of(arg.getUses(), [&](OpOperand &use) {
            auto other = dyn_cast<func::CallOp>(use.getOwner());
            if (!other || other.getCalleeAttr() != callSite.getCalleeAttr())
              return false;
            auto otherSlot = calleeInfo.find(use.getOperandNumber());
            return otherSlot != calleeInfo.end() &&
                   otherSlot->second == slot->second;
          }))
        continue;
      auto [entry, inserted] = callerInfo.try_emplace(position, slot->second);
      if (!inserted && entry->second != slot->second)
        return callSite.emitOpError(
            "caller argument forwards inconsistent tiling slots");
      deadIndicesInCaller.set(position);
    }
    return deadIndicesInCaller;
  }

private:
  /// Mapping from function argument index to the constantized tiling index
  /// in terms of the tiling function.
  using FuncArgIdx2TilingIdx = DenseMap<int, int>;

  DenseMap<Operation *, BitVector> op2DeadValues_;
  DenseMap<int, Operation *> tilingFuncReturnIdxToConstantOp_;
  DenseMap<StringRef, FuncArgIdx2TilingIdx> func2TilingDataInfo_;
  BitVector tilingFuncDeadResults_;
  SetVector<func::FuncOp> callersToModify_;
  SetVector<func::CallOp> callSitesToModify_;
};

} // namespace

std::unique_ptr<Pass> createConstantizeTilingDataPass() {
  return std::make_unique<ConstantizeTilingDataPass>();
}

} // namespace bishengir::abi
