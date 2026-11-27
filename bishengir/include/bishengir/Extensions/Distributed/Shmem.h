//===- Shmem.h ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_EXTENSIONS_DISTRIBUTED_SHMEM_H
#define BISHENGIR_EXTENSIONS_DISTRIBUTED_SHMEM_H

#include "llvm/ADT/StringRef.h"

namespace bishengir::distributed {
/// These queries accept the unmangled symbol from hivm.hir.custom.
bool inheritsProducerCore(llvm::StringRef symbol);
bool forwardsOperandLayout(llvm::StringRef symbol);

/// Accepts a callee from the generated LLVM module, including its ABI prefix.
bool isShmemRuntimeCall(llvm::StringRef callee);
} // namespace bishengir::distributed

#endif // BISHENGIR_EXTENSIONS_DISTRIBUTED_SHMEM_H
