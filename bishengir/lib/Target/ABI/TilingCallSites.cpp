//===-----------------------------TilingCallSites.cpp--------------------------------===//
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

#include "bishengir/Target/ABI/TilingCallSites.h"
#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "tiling-call-sites"
#define LDBG(X) LLVM_DEBUG(llvm::dbgs() << X << "\n")
using namespace mlir;
namespace bishengir::abi::tiling {
LogicalResult getCallerInfo(func::FuncOp callee, ModuleOp enclosingModule,
                            DenseMap<func::FuncOp, CallerInfo> &info) {
  auto uses = callee.getSymbolUses(enclosingModule);
  if (!uses)
    return callee.emitOpError("cannot enumerate tiling ABI callers");
  SmallVector<func::CallOp> calls;
  for (const auto &use : *uses) {
    auto call = dyn_cast<func::CallOp>(use.getUser());
    if (!call || !call->getParentOfType<func::FuncOp>())
      return use.getUser()->emitOpError(
          "expected a direct call from a function when changing the tiling "
          "ABI");
    calls.push_back(call);
  }
  for (func::CallOp callSite : calls) {
    auto callerOp = callSite->getParentOfType<func::FuncOp>();
    auto &callerInfo = info[callerOp];
    callerInfo.caller = callerOp;
    callerInfo.callerOriginalArgNumber = callerOp.getNumArguments();
    callerInfo.callee = callee;
    callerInfo.callSites.push_back(callSite);
  }
  return success();
}

SmallVector<Value> getCalleeTilingArguments(func::FuncOp callee,
                                            func::CallOp callSite) {
  SmallVector<Value> tilingOperands;
  for (const auto [idx, operand] : llvm::enumerate(callSite.getOperands())) {
    if (hacc::utils::isTilingArg(callee, idx))
      tilingOperands.push_back(operand);
  }
  return tilingOperands;
}

LogicalResult doFixCallSite(CallerInfo &callerInfo,
                            CallSiteBuilderInfo &builderInfo,
                            DenseMap<Operation *, Operation *> &irMap,
                            OpBuilder &opBuilder) {
  for (func::CallOp callSite : callerInfo.callSites) {
    LDBG("fixing call site: " << *callSite);
    auto newArgs = builderInfo.argBuilderFn(callSite, opBuilder);
    auto tilingArgs = getCalleeTilingArguments(callerInfo.callee, callSite);
    // If the arguments in the callee is the result of calling host tiling func,
    // check the validity.
    for (auto arg : tilingArgs) {
      auto calcTilingOp = arg.getDefiningOp<func::CallOp>();
      if (calcTilingOp && failed(checkCallCalcTilingWithTilingOperands(
                              calcTilingOp, tilingArgs))) {
        return failure();
      }
    }
    opBuilder.setInsertionPoint(callSite);
    if (failed(builderInfo.siteBuilderFn(callSite, opBuilder, newArgs, irMap)))
      return failure();
  }
  return success();
}

LogicalResult callSiteBuilderFnForTilingModification(
    func::CallOp callSite, OpBuilder &opBuilder,
    const SmallVector<Value> &newArguments,
    DenseMap<Operation *, Operation *> &irMap) {
  func::CallOp newCallSite = opBuilder.create<func::CallOp>(
      callSite.getLoc(), callSite.getResultTypes(), callSite.getCallee(),
      newArguments);
  LDBG("Generated new call site:\n" << *newCallSite);
  irMap.insert(std::make_pair(callSite, newCallSite));
  return success();
}

LogicalResult
checkCallCalcTilingWithTilingOperands(Operation *calcTilingOp,
                                      ArrayRef<Value> tilingOperands) {
  if (!isa<func::CallOp>(calcTilingOp) || tilingOperands.empty() ||
      calcTilingOp->getNumResults() != tilingOperands.size())
    return calcTilingOp->emitOpError(
        "tiling operands must cover every result of one calculate-tiling call");
  for (auto [idx, res] : llvm::enumerate(calcTilingOp->getResults())) {
    if (res != tilingOperands[idx]) {
      return calcTilingOp->emitError(
          "Calc tiling order and usage inconsistency");
    }
    if (!res.getType().isInteger(64)) {
      return calcTilingOp->emitError("Non i64 calculate tiling return type");
    }
  }
  return success();
}

LogicalResult verifyTilingFunc(func::FuncOp &tilingFunc) {
  // verify tiling func's return type
  for (auto [idx, res] :
       llvm::enumerate(tilingFunc.getFunctionType().getResults())) {
    if (!res.isInteger(64))
      return tilingFunc.emitError("Non i64 calculate tiling return type");

    // Check that the result is annotated with tiling key/tiling data
    // attributes.
    auto resTypeAttr = tilingFunc.getResultAttrOfType<hacc::KernelArgTypeAttr>(
        idx, hacc::KernelArgTypeAttr::name);
    if (!resTypeAttr)
      return tilingFunc.emitError("Result is not annotated with attributes");

    auto resultType = resTypeAttr.getArgType();
    // This is the constraint that the first tiling data has to be a tiling key.
    if (idx == 0 && resultType != hacc::KernelArgType::kTilingKey)
      return tilingFunc.emitError("The first result is not a tiling key");

    if (idx != 0 && resultType != hacc::KernelArgType::kTilingData)
      return tilingFunc.emitError("Result is not a tiling data");
  }
  return success();
}

LogicalResult deviceFuncsMatchTilingFunc(SmallVector<func::FuncOp> &deviceFuncs,
                                         func::FuncOp &tilingFunc) {
  if (failed(verifyTilingFunc(tilingFunc)))
    return failure();

  // verify the number of tiling data and the signature of all the device funcs
  if (deviceFuncs.empty())
    return tilingFunc.emitOpError(
        "expected at least one device function for this tiling ABI");
  auto goldenDeviceFuncTy = deviceFuncs.front().getFunctionType();
  for (auto [idx, deviceFunc] : llvm::enumerate(deviceFuncs)) {
    if (deviceFunc.getFunctionType() != goldenDeviceFuncTy)
      return deviceFunc.emitError("Device funcs' signature inconsistency");

    int tilingDataDeviceCount = 0;
    for (auto [idxArg, devArg] : llvm::enumerate(deviceFunc.getArguments())) {
      if (hacc::utils::isTilingArg(deviceFunc, idxArg)) {
        tilingDataDeviceCount++;
        if (!devArg.getType().isInteger(64))
          return deviceFunc.emitError("Non i64 device tiling data args");
      }
    }
    if (tilingDataDeviceCount != static_cast<int>(tilingFunc.getNumResults())) {
      return tilingFunc.emitError("Calc tiling order and usage inconsistency");
    }
  }
  return success();
}

} // namespace bishengir::abi::tiling
