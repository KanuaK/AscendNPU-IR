//===- CompilePassEnvironment.cpp
//------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CompilePassEnvironment.h"
#include "bishengir/InitAllDialects.h"
#include "bishengir/Target/LLVMIR/Dialect/All.h"
#include "bishengir/Tools/Utils/Utils.h"
#include "bishengir/Tools/bishengir-compile/Config.h"
#include "mlir/InitAllDialects.h"
#include "mlir/Target/LLVMIR/Dialect/All.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"

namespace bishengir {
/// A compile pass can return front-end, device or LLVM IR depending on its
/// stopping point. MLIR must load their constructors before the outer
/// PassManager starts. Interface extensions belong to the driver's context.
void registerCompileResultDialects(mlir::DialectRegistry &registry) {
  registry.insert<mlir::affine::AffineDialect, mlir::arith::ArithDialect,
                  mlir::bufferization::BufferizationDialect,
                  mlir::cf::ControlFlowDialect, mlir::DLTIDialect,
                  mlir::emitc::EmitCDialect, mlir::func::FuncDialect,
                  mlir::gpu::GPUDialect, mlir::linalg::LinalgDialect,
                  mlir::LLVM::LLVMDialect, mlir::math::MathDialect,
                  mlir::memref::MemRefDialect, mlir::scf::SCFDialect,
                  mlir::shape::ShapeDialect, mlir::tensor::TensorDialect,
                  mlir::ub::UBDialect, mlir::vector::VectorDialect>();
  registry.insert<mlir::annotation::AnnotationDialect,
                  mlir::ascend_dpx::AscendDPXDialect, mlir::bmu::BMUDialect,
                  mlir::hacc::HACCDialect, mlir::hfusion::HFusionDialect,
                  mlir::hivm::HIVMDialect, mlir::hivmave::AVEDialect,
                  mlir::hivm_regbaseintrins::HIVMRegbaseIntrinsDialect,
                  mlir::mathExt::MathExtDialect, memref_ext::MemRefExtDialect,
                  mlir::scope::ScopeDialect, mlir::symbol::SymbolDialect,
                  mlir::tv::TensorViewDialect, triton_ext::TritonExtDialect>();
#if BISHENGIR_ENABLE_TRITON_COMPILE
  registry
      .insert<mlir::triton::TritonDialect, mlir::triton::gpu::TritonGPUDialect,
              mlir::triton::instrument::TritonInstrumentDialect,
              mlir::triton::proton::ProtonDialect,
              mlir::triton::proton::gpu::ProtonGPUDialect>();
#endif
}

/// An embedding may only register parsing and passes (for example,
/// bishengir-opt). Device emission uses the same translations as the CLI.
void prepareEmbeddedCompiler(mlir::MLIRContext &context,
                             BiShengIRCompileMainConfig &config) {
  // Both drivers resolve their installed template bitcode relative to this
  // executable. Prefer the same installation as the embedding tool. Python
  // can also select the compiler through its activated environment.
  constexpr llvm::StringLiteral tool = "bishengir-compile";
  std::string host = getExecutablePath(
      tool.data(), reinterpret_cast<void *>(&prepareEmbeddedCompiler));
  llvm::StringRef bin = llvm::sys::path::parent_path(host);
  if (!bin.empty())
    if (auto sibling = llvm::sys::findProgramByName(tool, {bin}))
      config.setExecutablePath(*sibling);
  if (config.getExecutablePath().empty())
    if (auto selected = llvm::sys::findProgramByName(tool))
      config.setExecutablePath(*selected);

  mlir::DialectRegistry registry;
  mlir::registerAllToLLVMIRTranslations(registry);
  bishengir::registerAllToLLVMIRTranslations(registry);
  context.appendDialectRegistry(registry);
}
} // namespace bishengir
