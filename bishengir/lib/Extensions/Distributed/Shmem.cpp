//===- Shmem.cpp - SHMEM symbol contracts ------===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Extensions/Distributed/Shmem.h"
#include "llvm/ADT/StringSet.h"
#include <string>

namespace mlir::hivm {
// These data symbols are also exported by the historical HIVM header.

extern const llvm::StringSet<> shmemCoreTypeInferFromPreOp = {
    "aclshmem_int64_p",          "aclshmem_int32_p",
    "aclshmem_int16_p",          "aclshmem_int8_p",
    "aclshmem_uint64_p",         "aclshmem_uint32_p",
    "aclshmem_uint16_p",         "aclshmem_uint8_p",
    "aclshmemx_signal_op",       "aclshmem_fence",
    "aclshmemx_mte_quiet",       "aclshmem_atomic_add_int64",
    "aclshmem_atomic_add_uint64"};

extern const std::string kShmemPtr = "aclshmem_ptr";
extern const std::string kShmemConsumeToken = "aclshmem_consume_token";

} // namespace mlir::hivm

namespace bishengir::distributed {
bool inheritsProducerCore(llvm::StringRef symbol) {
  return mlir::hivm::shmemCoreTypeInferFromPreOp.contains(symbol);
}

bool forwardsOperandLayout(llvm::StringRef symbol) {
  return symbol.starts_with(mlir::hivm::kShmemPtr) ||
         symbol.starts_with(mlir::hivm::kShmemConsumeToken);
}

bool isShmemRuntimeCall(llvm::StringRef callee) {
  return callee.starts_with("_mlir_ciface_aclshmem");
}
} // namespace bishengir::distributed
