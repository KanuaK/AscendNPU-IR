//===- CompileTiming.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Pass/CompileTiming.h"

using namespace bishengir;

namespace {
thread_local CompileTiming *currentCompileTiming = nullptr;
} // namespace

mlir::TimingScope *bishengir::getCurrentCompileTimingScope() {
  return currentCompileTiming ? currentCompileTiming->getRootScope() : nullptr;
}

ScopedCompileTimingContext::ScopedCompileTimingContext(CompileTiming *timing)
    : previousTiming(currentCompileTiming) {
  currentCompileTiming = timing;
}

ScopedCompileTimingContext::~ScopedCompileTimingContext() {
  currentCompileTiming = previousTiming;
}

CompileTiming::CompileTiming() {
  mlir::applyDefaultTimingManagerCLOptions(manager);
  if (manager.isEnabled())
    rootScope = std::make_unique<mlir::TimingScope>(manager.getRootScope());
  context = std::make_unique<ScopedCompileTimingContext>(this);
}
