//===- DeviceConversion.cpp
//------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Conversion/ToHIVM/DeviceMapping.h"
#include "bishengir/Conversion/ToHIVM/Utils.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/BlockSyncPolicy.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

using namespace mlir;
namespace bishengir {
Operation *findHFusionInput(Operation *root, ImportableAttribute canImport) {
  AttrTypeWalker values;
  auto legacy = [](StringRef name) {
    return name == "hfusion" ? WalkResult::interrupt() : WalkResult::advance();
  };
  values.addWalk([&](Attribute attr) -> WalkResult {
    if (auto dict = dyn_cast<DictionaryAttr>(attr))
      for (auto entry : dict)
        if (entry.getName().strref().starts_with("hfusion."))
          return WalkResult::interrupt();
    return legacy(attr.getDialect().getNamespace());
  });
  values.addWalk([&](Type type) -> WalkResult {
    return legacy(type.getDialect().getNamespace());
  });
  Operation *found = nullptr;
  root->walk([&](Operation *op) {
    if (op->getName().getDialectNamespace() == "hfusion" ||
        llvm::any_of(op->getAttrs(),
                     [&](NamedAttribute entry) {
                       if (canImport && canImport(op, entry))
                         return false;
                       return entry.getName().strref().starts_with(
                                  "hfusion.") ||
                              values.walk(entry.getValue()).wasInterrupted();
                     }) ||
        llvm::any_of(
            op->getRegions(),
            [&](Region &region) {
              return llvm::any_of(region.getBlocks(), [&](Block &block) {
                return llvm::any_of(block.getArgumentTypes(), [&](Type t) {
                  return values.walk(t).wasInterrupted();
                });
              });
            }) ||
        llvm::any_of(
            op->getResultTypes(),
            [&](Type ty) { return values.walk(ty).wasInterrupted(); }) ||
        llvm::any_of(op->getOperandTypes(), [&](Type ty) {
          return values.walk(ty).wasInterrupted();
        })) {
      found = op;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return found;
}

DeviceMappingDialectInterface::~DeviceMappingDialectInterface() = default;

static LogicalResult runDeviceConversion(Operation *rootOp,
                                         DeviceConversionOptions options,
                                         AddInputPatterns addInputPatterns) {
  ModuleOp module = dyn_cast<ModuleOp>(rootOp);
  if (!module)
    module = rootOp->getParentOfType<ModuleOp>();
  DeviceMappingOptions mapping{options.matmul,
                               module && hacc::utils::isRegBasedArch(module)};
  RewritePatternSet patterns(rootOp->getContext());
  ConversionTarget target(*rootOp->getContext());
  populateLinalgToHIVM(patterns, target, mapping);
  if (addInputPatterns)
    addInputPatterns(patterns, target, mapping);
  if (failed(applyPartialConversion(rootOp, target, std::move(patterns))))
    return failure();
  auto status = rootOp->walk([options](func::FuncOp funcOp) {
    if (hacc::utils::isHost(funcOp))
      return WalkResult::advance();
    auto syncAtUsers = hivm::syncAtComputeUsers(funcOp);
    if (failed(syncAtUsers))
      return WalkResult::interrupt();
    if (*syncAtUsers)
      funcOp->setAttr(hivm::kSyncAtComputeUsers,
                      UnitAttr::get(funcOp.getContext()));
    if (options.enableUbufSaving) {
      funcOp->setAttr(hivm::EnableSavingUbAttr::name,
                      UnitAttr::get(funcOp.getContext()));
    }
    if (options.disableSizeAlignForCast) {
      funcOp->setAttr(hivm::DisableSizeAlignForCastAttr::name,
                      UnitAttr::get(funcOp.getContext()));
    }
    return WalkResult::advance();
  });
  if (status.wasInterrupted())
    return failure();

  rootOp->walk([](hivm::MmadL1Op op) {
    if (op.getNumResults() == 0)
      return;
    std::optional<Operation *> tileCubeMarkOp =
        bishengir::to_hivm::getAnnotateOpWithAttr(
            op.getResult(0), hivm::TileMixCubeNumAttr::name);
    if (tileCubeMarkOp.has_value()) {
      if (auto tileCubeAttrVal = (*tileCubeMarkOp)
                                     ->getAttrOfType<IntegerAttr>(
                                         hivm::TileMixCubeNumAttr::name)) {
        op->setAttr(hivm::TileMixCubeNumAttr::name, tileCubeAttrVal);
      }
    }
  });

  rootOp->walk([](annotation::MarkOp markOp) {
    if (markOp.isAnnotatedBy(hivm::TileMixCubeNumAttr::name) ||
        markOp.isAnnotatedBy("enable_i4")) {
      markOp.erase();
    }
  });
  return success();
}
LogicalResult lowerToDevice(Operation *root, DeviceConversionOptions options,
                            AddInputPatterns extension) {
  if (!extension)
    if (auto *legacy = findHFusionInput(root))
      return legacy->emitOpError(
          "requires HFusion compatibility when mapping this input");
  return runDeviceConversion(root, options, extension);
}
namespace {
class StandardToHIVM final
    : public PassWrapper<StandardToHIVM, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(StandardToHIVM)
  StandardToHIVM() = default;
  explicit StandardToHIVM(DeviceConversionOptions options,
                          bool acceptRegisteredInputs = false)
      : options(options), acceptRegisteredInputs(acceptRegisteredInputs) {}
  StringRef getArgument() const final {
    return acceptRegisteredInputs ? "map-input-to-hivm"
                                  : "convert-standard-to-hivm";
  }
  StringRef getDescription() const final {
    return "Map standard Linalg computation to Ascend device operations";
  }
  void getDependentDialects(DialectRegistry &registry) const final {
    hacc::func_ext::registerHACCDialectExtension(registry);
    registry.insert<hivm::HIVMDialect, annotation::AnnotationDialect,
                    affine::AffineDialect, arith::ArithDialect, scf::SCFDialect,
                    math::MathDialect, memref::MemRefDialect,
                    tensor::TensorDialect>();
  }
  void runOnOperation() final {
    AddInputPatterns extension = nullptr;
    if (auto *legacy = findHFusionInput(getOperation())) {
      if (auto *dialect = getContext().getLoadedDialect("hfusion");
          dialect && acceptRegisteredInputs)
        if (auto *model =
                dialect
                    ->getRegisteredInterface<DeviceMappingDialectInterface>())
          extension = model->getPatterns();
      if (!extension) {
        legacy->emitOpError(
            "requires HFusion compatibility when mapping this input");
        return signalPassFailure();
      }
    }
    if (failed(runDeviceConversion(getOperation(), options, extension)))
      signalPassFailure();
  }

private:
  DeviceConversionOptions options;
  bool acceptRegisteredInputs = false;
};
} // namespace
std::unique_ptr<Pass>
createStandardToHIVMPass(DeviceConversionOptions options) {
  return std::make_unique<StandardToHIVM>(options);
}
std::unique_ptr<Pass> createMapToDevicePass(DeviceConversionOptions options) {
  return std::make_unique<StandardToHIVM>(options,
                                          /*acceptRegisteredInputs=*/true);
}
} // namespace bishengir
