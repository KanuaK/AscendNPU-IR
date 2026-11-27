//===- DeviceLinker.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Target/CodeGen/DeviceLinker.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

LogicalResult bishengir::codegen::linkDeviceObjects(
    DeviceLinkMode mode, ArrayRef<StringRef> inputs, StringRef output,
    std::optional<StringRef> sdkRoot,
    function_ref<LogicalResult(SmallVectorImpl<StringRef> &)> run) {
  if (output.empty() || inputs.empty() ||
      (mode == DeviceLinkMode::Relocation && inputs.size() != 1))
    return failure();

  SmallVector<StringRef> args{"ld.lld", "-m", "aicorelinux", "-Ttext", "0"};
  if (mode == DeviceLinkMode::MixedObject)
    args.append(
        {"-z", "separate-loadable-segments", "-z", "norelro", "-q", "-r"});
  else
    args.append({inputs.front(), "-q", "-static"});

  std::string sanitizerDir;
  if (sdkRoot) {
    sanitizerDir = (Twine("-L") + *sdkRoot + "/tools/mssanitizer/lib64").str();
    args.append({sanitizerDir, "-lsanitizer_stub_dav-c220-vec",
                 "-lsanitizer_stub_dav-c220-cube"});
  }
  args.push_back("-o");
  const size_t outputArg = args.size();
  args.push_back(output);
  if (mode == DeviceLinkMode::MixedObject)
    args.append(inputs.begin(), inputs.end());

  if (output == "-")
    return run(args);

  auto temporary = sys::fs::TempFile::create(Twine(output) + ".tmp-%%%%%%");
  if (!temporary) {
    logAllUnhandledErrors(temporary.takeError(), errs(),
                          "cannot create linker output: ");
    return failure();
  }
  args[outputArg] = temporary->TmpName;
  if (failed(run(args))) {
    if (auto error = temporary->discard())
      logAllUnhandledErrors(std::move(error), errs(),
                            "cannot remove linker output: ");
    return failure();
  }
  if (auto error = temporary->keep(output)) {
    logAllUnhandledErrors(std::move(error), errs(),
                          "cannot publish linker output: ");
    return failure();
  }
  return success();
}
