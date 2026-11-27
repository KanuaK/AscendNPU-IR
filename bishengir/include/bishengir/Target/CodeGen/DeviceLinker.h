//===- DeviceLinker.h --- Ascend NPU compiler --------------------*- C++
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_TARGET_CODEGEN_DEVICELINKER_H
#define BISHENGIR_TARGET_CODEGEN_DEVICELINKER_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/LogicalResult.h"
#include <optional>

namespace bishengir::codegen {
enum class DeviceLinkMode { MixedObject, Relocation };

/// Link core objects or relocate a single object. run receives the complete
/// linker argument list (including argv[0]) and consumes it synchronously.
/// A named output is published only after the linker succeeds. Relocation
/// may read the existing output. An engaged sdkRoot enables sanitizer stubs.
llvm::LogicalResult linkDeviceObjects(
    DeviceLinkMode mode, llvm::ArrayRef<llvm::StringRef> inputs,
    llvm::StringRef output, std::optional<llvm::StringRef> sdkRoot,
    llvm::function_ref<
        llvm::LogicalResult(llvm::SmallVectorImpl<llvm::StringRef> &)>
        run);
} // namespace bishengir::codegen
#endif
