//===- BufferAliases.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Analysis/Access/BufferAliases.h"
#include "llvm/ADT/STLExtras.h"

using mlir::Value;

namespace bishengir::access {
llvm::ArrayRef<BufferAlias> BufferAliases::get(Value value) const {
  auto it = entries.find(value);
  if (it == entries.end())
    return {};
  return it->second;
}

static void recordAlias(llvm::SmallVectorImpl<BufferAlias> &aliases,
                        Value value, bool conditional) {
  auto it = llvm::find_if(
      aliases, [value](BufferAlias alias) { return alias.value == value; });
  if (it == aliases.end())
    aliases.push_back({value, conditional});
  else
    it->conditional |= conditional;
}

void BufferAliases::relate(Value lhs, Value rhs, bool conditional) {
  // Snapshot both sides before insertion. The sets may overlap, and updating
  // one direction must not change the input facts for the opposite direction.
  auto group = [&](Value value) {
    auto members = llvm::to_vector(get(value));
    recordAlias(members, value, /*conditional=*/false);
    return members;
  };
  auto left = group(lhs);
  auto right = group(rhs);
  for (BufferAlias a : left) {
    for (BufferAlias b : right) {
      bool guarded = a.conditional || conditional || b.conditional;
      recordAlias(entries[a.value], b.value, guarded);
      if (a.value != b.value)
        recordAlias(entries[b.value], a.value, guarded);
    }
  }
}
} // namespace bishengir::access
