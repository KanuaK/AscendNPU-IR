//===- CompileInvocation.cpp
//------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Compiler/ModuleResult.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/Bytecode/Encoding.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

namespace {
OwningOpRef<ModuleOp> copyModule(ModuleOp from, MLIRContext &to) {
  llvm::SmallVector<char> data;
  llvm::raw_svector_ostream stream(data);
  // The pinned LLVM dialect reads native load/store properties from newer
  // Triton producers, but its corresponding writeProperties emits no bytes.
  // For a local round trip, encode inherent properties as attributes.
  BytecodeWriterConfig config;
  config.setDesiredBytecodeVersion(bytecode::kNativePropertiesEncoding - 1);
  if (failed(writeBytecodeToFile(from, stream, config)))
    return {};
  // MLIR 19 writes resource alignment relative to the start of the file but
  // reads against absolute addresses. Every aligned blob has a nonzero file
  // offset, so its power-of-two alignment is at most the bytecode size.
  llvm::Align alignment(llvm::bit_floor(data.size()));
  auto buffer = llvm::WritableMemoryBuffer::getNewUninitMemBuffer(
      data.size(), "compile-pass", alignment);
  if (!buffer) {
    from.emitError("could not allocate buffer for compile-pass module");
    return {};
  }
  llvm::copy(data, buffer->getBufferStart());
  // This reader copies the blobs before the temporary buffer is released.
  return parseSourceString<ModuleOp>(
      llvm::StringRef(buffer->getBufferStart(), data.size()), &to);
}

Location copyLocation(Location from, Location fallback) {
  MLIRContext *to = fallback.getContext();
  if (auto file = dyn_cast<FileLineColLoc>(from))
    return FileLineColLoc::get(to, file.getFilename().getValue(),
                               file.getLine(), file.getColumn());
  if (auto name = dyn_cast<NameLoc>(from))
    return NameLoc::get(StringAttr::get(to, name.getName().getValue()),
                        copyLocation(name.getChildLoc(), fallback));
  if (auto call = dyn_cast<CallSiteLoc>(from))
    return CallSiteLoc::get(copyLocation(call.getCallee(), fallback),
                            copyLocation(call.getCaller(), fallback));
  if (auto fused = dyn_cast<FusedLoc>(from)) {
    llvm::SmallVector<Location> locations;
    for (Location loc : fused.getLocations())
      locations.push_back(copyLocation(loc, fallback));
    Attribute metadata;
    if (Attribute source = fused.getMetadata()) {
      if (auto str = dyn_cast<StringAttr>(source)) {
        metadata = StringAttr::get(to, str.getValue());
      } else {
        // Keep diagnostic metadata readable without loading a dialect in the
        // running parent. The published module retains its typed metadata.
        std::string description;
        llvm::raw_string_ostream out(description);
        source.print(out);
        metadata = StringAttr::get(to, description);
      }
    }
    return FusedLoc::get(locations, metadata, to);
  }
  if (auto opaque = dyn_cast<OpaqueLoc>(from))
    return copyLocation(opaque.getFallbackLocation(), fallback);
  if (isa<UnknownLoc>(from))
    return UnknownLoc::get(to);
  return fallback;
}
} // namespace

LogicalResult bishengir::compiler::runIsolatedCompile(ModuleOp caller,
                                                      CompileModule compile) {
  // A whole driver may run multiple top-level PassManagers and detached retry
  // attempts. MLIR forbids extending the dialect registry of the active pass.
  MLIRContext &parent = *caller.getContext();
  MLIRContext child(parent.getDialectRegistry(),
                    MLIRContext::Threading::DISABLED);
  if (parent.isMultithreadingEnabled())
    child.setThreadPool(parent.getThreadPool());
  child.allowUnregisteredDialects(parent.allowsUnregisteredDialects());
  child.printOpOnDiagnostic(parent.shouldPrintOpOnDiagnostic());
  child.printStackTraceOnDiagnostic(parent.shouldPrintStackTraceOnDiagnostic());

  ScopedDiagnosticHandler forward(&child, [&](Diagnostic &diagnostic) {
    Location loc = copyLocation(diagnostic.getLocation(), caller.getLoc());
    auto report = parent.getDiagEngine().emit(loc, diagnostic.getSeverity());
    report << diagnostic.str();
    for (const auto &note : diagnostic.getNotes())
      report.attachNote(copyLocation(note.getLocation(), loc)) << note.str();
  });

  auto input = copyModule(caller, child);
  if (!input)
    return failure();
  auto compiled = compile(std::move(input));
  if (failed(compiled))
    return failure();
  assert(*compiled && (*compiled)->getContext() == &child);
  auto output = copyModule(**compiled, parent);
  if (!output)
    return failure();
  return adoptModuleResult(caller, std::move(output));
}
