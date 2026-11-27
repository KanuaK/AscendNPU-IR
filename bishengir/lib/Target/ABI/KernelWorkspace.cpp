//===- KernelWorkspace.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Target/ABI/KernelWorkspace.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

using namespace mlir;

llvm::FailureOr<StringRef>
bishengir::abi::getWorkspaceOwner(func::FuncOp kernel, bool registerBased) {
  StringRef name = kernel.getSymName();
  if (!registerBased || !kernel->hasAttr(mlir::hivm::TPartOfMixAttr::name))
    return name;
  auto core = kernel->getAttrOfType<mlir::hivm::TFuncCoreTypeAttr>(
      mlir::hivm::TFuncCoreTypeAttr::name);
  if (core && ((core.getFuncCoreType() == mlir::hivm::TFuncCoreType::AIC &&
                name.consume_back("_mix_aic")) ||
               (core.getFuncCoreType() == mlir::hivm::TFuncCoreType::AIV &&
                name.consume_back("_mix_aiv"))))
    return name;
  return kernel.emitOpError(
      "split workspace kernel has inconsistent core type and name");
}

std::string bishengir::abi::getWorkspaceCallbackName(func::FuncOp kernel,
                                                     StringRef owner) {
  if (auto binding =
          kernel->getAttrOfType<hacc::InferWorkspaceShapeFunctionAttr>(
              hacc::InferWorkspaceShapeFunctionAttr::name))
    return binding.getFuncNameStr().str();
  return hacc::constructHostFunctionName(
      owner.str(), hacc::HostFuncType::kInferWorkspaceShapeFunction);
}

std::optional<int64_t>
bishengir::abi::getStaticWorkspaceCallbackBytes(func::FuncOp function) {
  if (!function || !hacc::utils::isHost(function) ||
      hacc::utils::getHostFuncType(function) !=
          hacc::HostFuncType::kInferWorkspaceShapeFunction ||
      function.getNumArguments() != 0 || function.getNumResults() != 1 ||
      !function.getResultTypes()[0].isIndex() ||
      !function.getBody().hasOneBlock() || function.getBody().front().empty())
    return std::nullopt;
  auto ret =
      dyn_cast<func::ReturnOp>(function.getBody().front().getTerminator());
  if (!ret || ret.getNumOperands() != 1)
    return std::nullopt;
  auto value = ret.getOperand(0).getDefiningOp<arith::ConstantIndexOp>();
  if (!value || value.value() < 0)
    return std::nullopt;
  return value.value();
}
