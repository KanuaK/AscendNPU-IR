//===- TilingCallSites.h --------------------------------------------------===//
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

#ifndef BISHENGIR_TARGET_ABI_TILINGCALLSITES_H
#define BISHENGIR_TARGET_ABI_TILINGCALLSITES_H
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include <cstddef>
#include <functional>

namespace bishengir::abi::tiling {
/// Caller information.
struct CallerInfo {
  mlir::func::FuncOp caller;
  /// Callers original argument number.
  std::size_t callerOriginalArgNumber;
  /// Function called by the caller.
  mlir::func::FuncOp callee;
  /// Call sites within the caller calling callee.
  llvm::SmallVector<mlir::func::CallOp> callSites;
};

using CallSiteArgsBuilderFn = std::function<llvm::SmallVector<mlir::Value>(
    /*callSite=*/mlir::func::CallOp, mlir::OpBuilder &)>;

struct CallSiteBuilderInfo;
using CallSiteBuilderFn = std::function<llvm::LogicalResult(
    /*callSite=*/mlir::func::CallOp, mlir::OpBuilder &,
    /*newArgs=*/const llvm::SmallVector<mlir::Value> &,
    /*irMap=*/llvm::DenseMap<mlir::Operation *, mlir::Operation *> &)>;

llvm::LogicalResult callSiteBuilderFnForTilingModification(
    mlir::func::CallOp callSite, mlir::OpBuilder &opBuilder,
    const llvm::SmallVector<mlir::Value> &newArguments,
    llvm::DenseMap<mlir::Operation *, mlir::Operation *> &irMap);

/// Information needed to construct new callee.
struct CallSiteBuilderInfo {
  /// Function to create arguments for new call site.
  CallSiteArgsBuilderFn argBuilderFn;
  /// Function to create new call site.
  CallSiteBuilderFn siteBuilderFn;
};

/// Get callee's caller's information.
llvm::LogicalResult
getCallerInfo(mlir::func::FuncOp callee, mlir::ModuleOp enclosingModule,
              llvm::DenseMap<mlir::func::FuncOp, CallerInfo> &info);

/// Get call site arguments that corresponds to tiling data arguments in callee.
llvm::SmallVector<mlir::Value>
getCalleeTilingArguments(mlir::func::FuncOp callee,
                         mlir::func::CallOp callSite);
/// Fix the call sites by replacing arguments.
llvm::LogicalResult
doFixCallSite(CallerInfo &callerInfo, CallSiteBuilderInfo &builderInfo,
              llvm::DenseMap<mlir::Operation *, mlir::Operation *> &irMap,
              mlir::OpBuilder &opBuilder);

/// Crosscheck tiling function call with tiling operands.
llvm::LogicalResult checkCallCalcTilingWithTilingOperands(
    mlir::Operation *calcTilingOp, llvm::ArrayRef<mlir::Value> tilingOperands);

/// Tiling functions should only be returning i64.
llvm::LogicalResult verifyTilingFunc(mlir::func::FuncOp &tilingFunc);

/// Crosscheck device functions with the tiling function.
llvm::LogicalResult
deviceFuncsMatchTilingFunc(llvm::SmallVector<mlir::func::FuncOp> &deviceFuncs,
                           mlir::func::FuncOp &tilingFunc);
} // namespace bishengir::abi::tiling
#endif
