//===- InputPipeline.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Compiler/InputPipeline.h"
#include "bishengir/Conversion/Compute/TensorCompute.h"
#include "bishengir/Conversion/ToHIVM/DeviceMapping.h"
#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Frontend/TritonKernel.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringSwitch.h"

using namespace mlir;
namespace bishengir::compiler {
namespace {
struct ImportBarrier : OpRewritePattern<gpu::BarrierOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(gpu::BarrierOp op,
                                PatternRewriter &rewriter) const final {
    rewriter.replaceOpWithNewOp<hivm::PipeBarrierOp>(
        op, hivm::PipeAttr::get(op.getContext(), hivm::PIPE::PIPE_ALL));
    return success();
  }
};
static void addCompute(RewritePatternSet &patterns) {
  compute::populateArithmetic(patterns);
  compute::populateMath(patterns);
  compute::populateTensorElementwiseFallback(patterns);
  patterns.add<ImportBarrier>(patterns.getContext());
}
static bool hasTensorResult(Operation *op) {
  return llvm::any_of(op->getResultTypes(),
                      [](Type type) { return isa<TensorType>(type); });
}

// Reshape extents are shape metadata. Keep their dense constant available to
// tensor.reshape, including non-splats such as the row and column extents.
static bool isReshapeShape(arith::ConstantOp op) {
  auto extents = dyn_cast<DenseIntElementsAttr>(op.getValue());
  return extents && isa<RankedTensorType>(op.getType()) &&
         cast<RankedTensorType>(op.getType()).getRank() == 1 &&
         !op->use_empty() && llvm::all_of(op->getUses(), [](OpOperand &use) {
           auto reshape = dyn_cast<tensor::ReshapeOp>(use.getOwner());
           return reshape && use.getOperandNumber() == 1;
         });
}

class ImportStandardKernel final
    : public PassWrapper<ImportStandardKernel, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ImportStandardKernel)
  explicit ImportStandardKernel(bool disableFFTS) : disableFFTS(disableFFTS) {}
  StringRef getArgument() const final {
    return "import-standard-triton-kernel";
  }
  StringRef getDescription() const final {
    return "Import pre-tiled tensor compute, barriers and the Triton entry ABI";
  }
  void getDependentDialects(DialectRegistry &registry) const final {
    hacc::func_ext::registerHACCDialectExtension(registry);
    registry.insert<hacc::HACCDialect, hivm::HIVMDialect, linalg::LinalgDialect,
                    arith::ArithDialect, tensor::TensorDialect>();
  }
  void runOnOperation() final {
    auto module = getOperation();
    if (!canImportStandardKernel(module)) {
      module.emitOpError("expected a pre-tiled Triton kernel with supported "
                         "standard operations");
      return signalPassFailure();
    }
    frontend::importTritonComputeHints(module);
    RewritePatternSet patterns(&getContext());
    addCompute(patterns);
    ConversionTarget target(getContext());
    target.addLegalDialect<linalg::LinalgDialect, tensor::TensorDialect,
                           hivm::HIVMDialect>();
    target.addIllegalOp<gpu::BarrierOp>();
    target.addDynamicallyLegalDialect<arith::ArithDialect, math::MathDialect>(
        [](Operation *op) {
          if (auto constant = dyn_cast<arith::ConstantOp>(op))
            return !hasTensorResult(op) || isReshapeShape(constant);
          return !hasTensorResult(op);
        });
    auto device = hacc::utils::getTargetDevice(module);
    bool prependFFTS =
        !disableFFTS && device && hacc::utils::isFFTSSupportedArch(*device);
    if (failed(frontend::importTritonDebugCalls(module)) ||
        failed(applyPartialConversion(module, target, std::move(patterns))) ||
        failed(frontend::importTritonKernelABI(module, prependFFTS)))
      signalPassFailure();
  }

private:
  bool disableFFTS;
};

class SelectKernelFrontend final
    : public PassWrapper<SelectKernelFrontend, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SelectKernelFrontend)
  SelectKernelFrontend(OpPassManager compat, bool disableFFTS)
      : compatibility(std::move(compat)) {
    standard.addPass(createImportStandardKernelPass(disableFFTS));
  }
  void getDependentDialects(DialectRegistry &registry) const final {
    standard.getDependentDialects(registry);
    compatibility.getDependentDialects(registry);
  }
  StringRef getArgument() const final {
    return "select-triton-kernel-frontend";
  }
  StringRef getDescription() const final {
    return "Select the frontend from the pre-tiled kernel's input operations";
  }
  void runOnOperation() final {
    ModuleOp module = getOperation();
    auto &selected = canImportStandardKernel(module) ? standard : compatibility;
    if (failed(runPipeline(selected, module)))
      signalPassFailure();
  }

private:
  OpPassManager standard{ModuleOp::getOperationName()};
  OpPassManager compatibility;
};
} // namespace

bool canImportStandardKernel(ModuleOp module) {
  if (findHFusionInput(module, frontend::canImportTritonComputeAttribute))
    return false;
  RewritePatternSet patterns(module.getContext());
  addCompute(patterns);
  llvm::DenseSet<OperationName> roots;
  for (auto &pattern : patterns.getNativePatterns())
    if (auto root = pattern->getRootKind())
      roots.insert(*root);
  bool entry = false;
  auto status = module.walk([&](Operation *op) {
    if (auto function = dyn_cast<func::FuncOp>(op))
      entry |= function->hasAttr("global_kernel");
    // Calls may encode adapter intrinsics whose meaning is supplied by the
    // compatibility importer. Its device target also handles mixed SIMT IR.
    StringRef dialect = op->getName().getDialectNamespace();
    if (!llvm::StringSwitch<bool>(dialect)
             .Cases("builtin", "func", "linalg", "arith", "math", true)
             .Cases("scf", "affine", "memref", "tensor", "bufferization", true)
             .Cases("hacc", "hivm", "gpu", "scope", "annotation", true)
             .Cases("memref_ext", "proton", "tv", "cf", true)
             .Default(false))
      return WalkResult::interrupt();
    if (auto call = dyn_cast<func::CallOp>(op);
        call && !frontend::isTritonDebugCall(call))
      return WalkResult::interrupt();
    if (isa<linalg::GenericOp>(op) && op->hasAttr("GenericAtomicRMW"))
      return WalkResult::interrupt();
    if (dialect == "linalg" &&
        !isa<linalg::FillOp, linalg::CopyOp, linalg::BroadcastOp,
             linalg::TransposeOp, linalg::MatmulOp, linalg::ReduceOp,
             linalg::ElemwiseUnaryOp, linalg::ElemwiseBinaryOp,
             linalg::GenericOp, linalg::IndexOp, linalg::BatchMatmulOp,
             linalg::MatmulTransposeAOp, linalg::MatmulTransposeBOp,
             linalg::YieldOp>(op))
      return WalkResult::interrupt();
    if ((dialect == "arith" || dialect == "math") && hasTensorResult(op)) {
      if (!roots.contains(op->getName()) &&
          !compute::canScalarizeTensorElementwise(op))
        return WalkResult::interrupt();
      if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
        auto dense = dyn_cast<DenseIntOrFPElementsAttr>(constant.getValue());
        if ((!dense || !dense.isSplat()) && !isReshapeShape(constant))
          return WalkResult::interrupt();
      }
    }
    if (dialect == "gpu" && !isa<gpu::BarrierOp>(op))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  return entry && !status.wasInterrupted();
}

void addInputPipeline(
    OpPassManager &pm, bool preTiled,
    llvm::function_ref<void(OpPassManager &)> addCompatibility,
    bool disableFFTS) {
  if (!preTiled) {
    addCompatibility(pm);
    return;
  }
  OpPassManager compatibility(ModuleOp::getOperationName());
  addCompatibility(compatibility);
  pm.addPass(std::make_unique<SelectKernelFrontend>(std::move(compatibility),
                                                    disableFFTS));
}
std::unique_ptr<Pass> createImportStandardKernelPass(bool disableFFTS) {
  return std::make_unique<ImportStandardKernel>(disableFFTS);
}
} // namespace bishengir::compiler
