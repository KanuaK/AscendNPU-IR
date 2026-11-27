//===- TritonKernel.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Frontend/TritonKernel.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/SetVector.h"

using namespace mlir;

namespace {
struct KernelEntry {
  func::FuncOp function;
  std::optional<unsigned> workspace;
  std::optional<unsigned> lock;
};

static LogicalResult getHiddenArgument(func::FuncOp function, StringRef name,
                                       std::optional<unsigned> &index) {
  Attribute attr = function->getAttr(name);
  if (!attr)
    return success();
  auto integer = dyn_cast<IntegerAttr>(attr);
  if (!integer || integer.getValue().isNegative() ||
      integer.getValue().uge(function.getNumArguments()))
    return function.emitOpError() << name << " must index a kernel argument";
  index = static_cast<unsigned>(integer.getValue().getLimitedValue());
  return success();
}

static void markArgument(func::FuncOp function, unsigned index,
                         hacc::KernelArgType kind) {
  auto attr = hacc::createHACCKernelArgAttr(function.getContext(), kind);
  function.setArgAttr(index, attr.getName(), attr.getValue());
}
} // namespace

llvm::LogicalResult
bishengir::frontend::importTritonKernelABI(ModuleOp module, bool prependFFTS) {
  SmallVector<KernelEntry> entries;
  auto status = module.walk([&](func::FuncOp function) {
    if (!function->hasAttr("global_kernel"))
      return WalkResult::advance();
    if (!isa<hacc::HACCFunction>(function.getOperation())) {
      function.emitOpError(
          "Triton ABI import requires the HACC function extension");
      return WalkResult::interrupt();
    }
    KernelEntry entry{function, std::nullopt, std::nullopt};
    if (failed(
            getHiddenArgument(function, "WorkspaceArgIdx", entry.workspace)) ||
        failed(getHiddenArgument(function, "SyncBlockLockArgIdx", entry.lock)))
      return WalkResult::interrupt();
    if (entry.workspace && entry.workspace == entry.lock) {
      function.emitOpError(
          "workspace and sync-block lock must use distinct arguments");
      return WalkResult::interrupt();
    }
    if (prependFFTS) {
      for (unsigned i = 0; i < function.getNumArguments(); ++i) {
        if (hacc::utils::isKernelArg(function, i,
                                     hacc::KernelArgType::kFFTSBaseAddr) &&
            (i != 0 || !function.getArgumentTypes()[i].isInteger(64) ||
             entry.lock == i || entry.workspace == i)) {
          function.emitOpError(
              "expected a distinct leading i64 FFTS base address");
          return WalkResult::interrupt();
        }
      }
      if (!SymbolTable::symbolKnownUseEmpty(function, module)) {
        function.emitOpError(
            "cannot change a referenced Triton entry signature");
        return WalkResult::interrupt();
      }
    }
    entries.push_back(entry);
    return WalkResult::advance();
  });
  if (status.wasInterrupted())
    return failure();

  SmallVector<std::pair<func::FuncOp, unsigned>> gmArguments;
  if (hacc::utils::isRegBasedArch(module)) {
    auto customStatus = module.walk([&](Operation *op) {
      if (!isa<hivm::CustomOp, hivm::CustomMacroOp>(op))
        return WalkResult::advance();
      auto indices =
          op->getAttrOfType<DenseI32ArrayAttr>("gm_addr_args_indices");
      if (!indices)
        return WalkResult::advance();
      auto function = op->getParentOfType<func::FuncOp>();
      for (int32_t index : indices.asArrayRef()) {
        if (index < 0 || static_cast<unsigned>(index) >= op->getNumOperands()) {
          op->emitOpError(
              "gm_addr_args_indices contains an invalid operand index ")
              << index;
          return WalkResult::interrupt();
        }
        Value address = op->getOperand(index);
        if (!isa<BaseMemRefType>(address.getType())) {
          op->emitOpError("gm_addr_args_indices must name a memref operand");
          return WalkResult::interrupt();
        }
        auto origins = mlir::utils::collectMemRefOrigins(address);
        bool hasUnknown = origins.empty();
        for (Value root : origins) {
          auto arg = dyn_cast<BlockArgument>(root);
          if (!function || !arg || arg.getOwner() != &function.front()) {
            hasUnknown = true;
            continue;
          }
          auto type = dyn_cast<MemRefType>(root.getType());
          if (!type || type.getRank() != 1) {
            op->emitOpError(
                "a GM kernel address requires a rank-one memref descriptor");
            return WalkResult::interrupt();
          }
          gmArguments.emplace_back(function, arg.getArgNumber());
        }
        if (hasUnknown)
          op->emitWarning(
              "GM operand does not resolve to a kernel argument on every path");
      }
      return WalkResult::advance();
    });
    if (customStatus.wasInterrupted())
      return failure();
  }

  for (auto [function, index] : gmArguments) {
    for (const auto &entry : entries) {
      if (entry.function == function &&
          (entry.workspace == index || entry.lock == index))
        return function.emitOpError("a custom GM address cannot share a hidden "
                                    "workspace or lock argument");
    }
  }
  for (auto [function, index] : gmArguments)
    markArgument(function, index, hacc::KernelArgType::kGMAddr);
  for (KernelEntry &entry : entries) {
    hacc::utils::setDeviceEntry(entry.function);
    entry.function->removeAttr("global_kernel");
    if (entry.workspace)
      markArgument(entry.function, *entry.workspace,
                   hacc::KernelArgType::kWorkspace);
    if (entry.lock)
      markArgument(entry.function, *entry.lock,
                   hacc::KernelArgType::kSyncBlockLock);
    if (prependFFTS)
      hacc::utils::insertFFTSBaseAddress(entry.function, 0);
  }
  if (hacc::utils::isMemBasedArch(module))
    module->setAttr(mlir::utils::kMemrefAsPtr,
                    UnitAttr::get(module.getContext()));
  return success();
}

bool bishengir::frontend::isTritonDebugCall(func::CallOp call) {
  auto name = call.getCallee();
  return name.starts_with("triton_assert") || name.starts_with("triton_print");
}

LogicalResult bishengir::frontend::importTritonDebugCalls(ModuleOp module) {
  SmallVector<std::pair<func::CallOp, func::FuncOp>> calls;
  llvm::SetVector<Operation *> declarations;
  auto status = module.walk([&](func::CallOp call) {
    if (!isTritonDebugCall(call))
      return WalkResult::advance();
    auto function = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
        call, call.getCalleeAttr());
    bool print = call.getCallee().starts_with("triton_print");
    if (!function || !function.isDeclaration() || call.getNumResults() != 0 ||
        (print && (!function->getAttrOfType<StringAttr>("prefix") ||
                   !function->getAttrOfType<BoolAttr>("hex"))) ||
        (!print && (!function->getAttrOfType<StringAttr>("msg") ||
                    call.getNumOperands() != 1))) {
      call.emitOpError("expected a valid Triton device debug declaration");
      return WalkResult::interrupt();
    }
    if (!print && !getElementTypeOrSelf(call.getOperand(0)).isInteger(1)) {
      call.emitOpError("device assert requires a boolean condition");
      return WalkResult::interrupt();
    }
    calls.emplace_back(call, function);
    if (function.isPrivate())
      declarations.insert(function.getOperation());
    return WalkResult::advance();
  });
  if (status.wasInterrupted())
    return failure();
  for (auto [call, function] : calls) {
    OpBuilder b(call);
    bool print = call.getCallee().starts_with("triton_print");
    auto prefix = function->getAttrOfType<StringAttr>(print ? "prefix" : "msg")
                      .getValue();
    bool hex = print && function->getAttrOfType<BoolAttr>("hex").getValue();
    auto signs = function->getAttrOfType<DenseI32ArrayAttr>("isSigned");
    if (print && call.getNumOperands() == 0)
      emitTritonPrintPrefix(b, call.getLoc(), prefix);
    for (auto [i, operand] : llvm::enumerate(call.getOperands())) {
      Value value = operand;
      if (!print)
        if (auto type = dyn_cast<RankedTensorType>(value.getType()))
          value = b.create<arith::ExtUIOp>(call.getLoc(),
                                           type.clone(b.getI8Type()), value);
      auto debug = b.create<hivm::DebugOp>(
          call.getLoc(), print ? "print" : "assert", prefix, hex, value);
      if (print && signs && i < static_cast<size_t>(signs.size()))
        debug->setAttr("is_signed", b.getDenseI32ArrayAttr({signs[i]}));
    }
    call.erase();
  }
  for (Operation *declaration : declarations)
    if (SymbolTable::symbolKnownUseEmpty(declaration,
                                         declaration->getParentOp()))
      declaration->erase();
  return success();
}

void bishengir::frontend::emitTritonPrintPrefix(OpBuilder &builder,
                                                Location loc,
                                                StringRef prefix) {
  // For this DebugOp form the scalar operand is the UTF-8 byte count.
  Value length = builder.create<arith::ConstantOp>(
      loc, builder.getI64IntegerAttr(prefix.size()));
  builder.create<hivm::DebugOp>(loc, "print_prefix", prefix, false, length);
}
