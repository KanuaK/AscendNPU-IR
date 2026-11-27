//===- Synchronization.h --- Ascend NPU compiler --------------------*- C++
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_TRANSFORMS_SYNC_SYNCHRONIZATION_H
#define BISHENGIR_TRANSFORMS_SYNC_SYNCHRONIZATION_H

#include <string>

namespace mlir {
class OpPassManager;
}

namespace bishengir::sync {
enum class IntraCoreMode { Explicit, Graph, Legacy, BarrierAll };
struct IntraCoreOptions {
  IntraCoreMode mode = IntraCoreMode::Graph;
  bool useUnitFlags = false;
  bool assumeAliveLoops = false;
  std::string solverVersion = "v2";
};
/// Add per-function synchronization to a module pipeline after local planning.
void addIntraCoreSynchronization(mlir::OpPassManager &pm,
                                 const IntraCoreOptions &options);

enum class CrossCoreMode { Graph, Legacy };
struct CrossCoreOptions {
  CrossCoreMode mode = CrossCoreMode::Graph;
  bool preload = false;
  unsigned workspaceMultiBufferCount = 0;
  bool blockAll = false;
  bool forceRegisterBased = false;
  bool assumeAliveLoops = false;
  bool disableAutoInjectBlockSync = false;
  std::string solverVersion = "v2";
};
/// Mark both exchange endpoints, pair them and clear temporary marks on the
/// unsplit MIX module. Legacy explicit sync still processes existing markers.
void addCrossCoreSynchronization(mlir::OpPassManager &pm,
                                 const CrossCoreOptions &options);
} // namespace bishengir::sync

#endif // BISHENGIR_TRANSFORMS_SYNC_SYNCHRONIZATION_H
