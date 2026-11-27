//===- AtomicMemoryAccess.h
//------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_INTERFACES_ATOMICMEMORYACCESS_H
#define BISHENGIR_INTERFACES_ATOMICMEMORYACCESS_H
#include "mlir/IR/OpDefinition.h"
namespace bishengir {
/// The operation issues an indivisible update to a memory location.
template <class Op>
class AtomicMemoryAccess
    : public mlir::OpTrait::TraitBase<Op, AtomicMemoryAccess> {};
} // namespace bishengir
#endif
