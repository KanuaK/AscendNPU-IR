//===- AtomicMemoryAccess.td ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_INTERFACES_ATOMICMEMORYACCESS_TD
#define BISHENGIR_INTERFACES_ATOMICMEMORYACCESS_TD
include "mlir/IR/OpBase.td"
def NPU_AtomicMemoryAccess : NativeOpTrait<"AtomicMemoryAccess"> {
  let cppNamespace = "::bishengir";
}
#endif
