//===- KernelTransforms.h --- Ascend NPU compiler --------------------*- C++
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_TRANSFORMS_TENSOR_KERNELTRANSFORMS_H
#define BISHENGIR_TRANSFORMS_TENSOR_KERNELTRANSFORMS_H

#include "llvm/ADT/SmallVector.h"
#include <cstdint>
#include <string>

namespace mlir {
class OpPassManager;
}

namespace bishengir::tensor {
/// Graph-level fusion and outlining. A tiled Triton kernel enters the
/// pipeline after this stage and keeps its existing program boundary.
struct KernelFusionOptions {
  int maxHorizontalFusionSize = -1;
  bool enableMultiKernel = false;
};
void addKernelFormation(mlir::OpPassManager &pm,
                        const KernelFusionOptions &options);

enum class GraphPhase { BeforeFlatten, BeforeTiling, AfterTiling };
void addGraphCanonicalization(mlir::OpPassManager &pm, GraphPhase phase,
                              bool preserveAlignedSlices = false);

struct GraphTilingOptions {
  unsigned blockDim = 1;
  bool enableAutoMultiBuffer = false;
  bool enableDeterministicComputing = true;
  int64_t maxBufferCountTuning = 0;
  llvm::SmallVector<int64_t> cubeTilingTuning;
  bool enableCountBufferDmaOpt = false;
  std::string externalTilingFuncPath = "-";
  bool enableManageHostResources = false;
  bool enableSymbolAnalysis = false;
  bool enableOpsReorder = false;
  bool enableMultiKernel = false;
};
/// Tile outlined graph functions, pack their Host tiling results, then wrap
/// the single-kernel Host entry. Expects a module pass manager.
void addGraphTiling(mlir::OpPassManager &pm, const GraphTilingOptions &options);
} // namespace bishengir::tensor

#endif // BISHENGIR_TRANSFORMS_TENSOR_KERNELTRANSFORMS_H
