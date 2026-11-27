//===- ProtonScopes.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Extensions/Instrumentation/ProtonScopes.h"
#include "bishengir/Dialect/HIVM/IR/HIVMProtonOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"

using namespace mlir;
using mlir::triton::proton::RecordOp;

namespace bishengir::instrumentation {
namespace {
LogicalResult analyzeRecord(RecordOp record, SmallVectorImpl<uint32_t> &active,
                            size_t inheritedDepth, ProtonScopes &plan) {
  StringRef name = record.getName();
  if (record.getIsStart()) {
    if (llvm::any_of(active,
                     [&](uint32_t id) { return plan.scopes[id].name == name; }))
      return record.emitError("scope name '") << name << "' is already active";
    if (plan.scopes.size() >= hivm::proton::kMaxInstrumentedScopeCount)
      return record.emitError("too many A5 Proton scopes; the experimental "
                              "drain protocol allows at most ")
             << hivm::proton::kMaxInstrumentedScopeCount
             << " scopes per module";
    auto id = static_cast<uint32_t>(plan.scopes.size());
    int32_t parent = active.empty() ? -1 : static_cast<int32_t>(active.back());
    plan.scopes.push_back({name.str(), parent});
    active.push_back(id);
    plan.boundaries.push_back({record, id});
    return success();
  }
  if (active.size() == inheritedDepth)
    return record.emitError("scope end crosses a block or region boundary");
  auto id = active.back();
  if (plan.scopes[id].name != name)
    return record.emitError("scope end '")
           << name << "' does not match active scope '" << plan.scopes[id].name
           << "'";
  active.pop_back();
  plan.boundaries.push_back({record, id});
  return success();
}

LogicalResult analyzeRegion(Region &region, ArrayRef<uint32_t> inherited,
                            ProtonScopes &plan) {
  for (Block &block : region) {
    SmallVector<uint32_t> active(inherited);
    for (Operation &op : block) {
      if (auto record = dyn_cast<RecordOp>(op)) {
        if (failed(analyzeRecord(record, active, inherited.size(), plan)))
          return failure();
        continue;
      }
      if (isa<FunctionOpInterface>(op))
        continue;
      for (Region &nested : op.getRegions())
        if (failed(analyzeRegion(nested, active, plan)))
          return failure();
    }
    if (active.size() != inherited.size())
      return block.getParentOp()->emitError(
          "A5 Proton scope must end in the block where it starts");
  }
  return success();
}
} // namespace

FailureOr<ProtonScopes> analyzeProtonScopes(ModuleOp module) {
  ProtonScopes plan;
  SmallVector<RecordOp> records;
  module.walk([&](RecordOp record) { records.push_back(record); });
  if (records.empty())
    return plan;
  WalkResult functions =
      module.walk<WalkOrder::PreOrder>([&](FunctionOpInterface func) {
        if (func.isExternal() || func->getParentOfType<FunctionOpInterface>())
          return WalkResult::advance();
        if (failed(analyzeRegion(func.getFunctionBody(), {}, plan)))
          return WalkResult::interrupt();
        return WalkResult::skip();
      });
  if (functions.wasInterrupted())
    return failure();

  // Each valid record occurs in exactly one function's region traversal.
  if (plan.boundaries.size() == records.size())
    return plan;
  llvm::SmallPtrSet<Operation *, 16> mapped;
  for (const ProtonBoundary &boundary : plan.boundaries)
    mapped.insert(boundary.record);
  for (RecordOp record : records) {
    if (!mapped.contains(record)) {
      record.emitError("A5 Proton records must be nested in a function");
      return failure();
    }
  }
  return plan;
}
} // namespace bishengir::instrumentation
