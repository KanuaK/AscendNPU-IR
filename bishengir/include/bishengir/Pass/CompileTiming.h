//===- CompileTiming.h ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_PASS_COMPILETIMING_H
#define BISHENGIR_PASS_COMPILETIMING_H

#include "mlir/Support/Timing.h"
#include <memory>

namespace bishengir {
struct ScopedCompileTimingContext;

struct CompileTiming {
  mlir::DefaultTimingManager manager;
  std::unique_ptr<mlir::TimingScope> rootScope;
  std::unique_ptr<ScopedCompileTimingContext> context;

  CompileTiming();
  mlir::TimingScope *getRootScope() const { return rootScope.get(); }
};

mlir::TimingScope *getCurrentCompileTimingScope();

struct ScopedCompileTimingContext {
  explicit ScopedCompileTimingContext(CompileTiming *timing);
  ~ScopedCompileTimingContext();

private:
  CompileTiming *previousTiming = nullptr;
};
} // namespace bishengir

#endif // BISHENGIR_PASS_COMPILETIMING_H
