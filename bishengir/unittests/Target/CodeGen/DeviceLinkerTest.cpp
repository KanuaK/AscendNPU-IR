//===- DeviceLinkerTest.cpp
//------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Target/CodeGen/DeviceLinker.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"
#include "gtest/gtest.h"

using namespace llvm;
using namespace bishengir::codegen;

namespace {
class DeviceLinkerTest : public ::testing::Test {
protected:
  SmallString<128> directory;
  SmallString<128> object;
  void SetUp() override {
    ASSERT_FALSE(sys::fs::createUniqueDirectory("npu-device-link", directory));
    object = directory;
    sys::path::append(object, "kernel.o");
  }
  void TearDown() override { (void)sys::fs::remove_directories(directory); }
  static LogicalResult writeObject(StringRef path, StringRef contents) {
    std::error_code ec;
    raw_fd_ostream stream(path, ec);
    if (ec)
      return failure();
    stream << contents;
    stream.close();
    return success(!stream.has_error());
  }
};

TEST_F(DeviceLinkerTest, PublishOnlySuccessfulRelocations) {
  ASSERT_TRUE(succeeded(writeObject(object, "first object")));
  for (bool succeed : {false, true}) {
    auto result =
        linkDeviceObjects(DeviceLinkMode::Relocation, {object}, object,
                          std::nullopt, [&](SmallVectorImpl<StringRef> &args) {
                            EXPECT_TRUE(llvm::is_contained(args, object.str()));
                            EXPECT_TRUE(llvm::is_contained(args, "-static"));
                            auto output = llvm::find(args, "-o");
                            if (output == args.end() || ++output == args.end())
                              return failure();
                            EXPECT_NE(*output, object.str());
                            if (failed(writeObject(*output, "relocated")))
                              return failure();
                            return success(succeed);
                          });
    EXPECT_EQ(succeeded(result), succeed);
    auto data = MemoryBuffer::getFile(object);
    ASSERT_TRUE(static_cast<bool>(data));
    EXPECT_EQ((*data)->getBuffer(), succeed ? "relocated" : "first object");
  }
}

TEST_F(DeviceLinkerTest, BothCoreObjectsAndSanitizerStubsReachTheLinker) {
  auto result = linkDeviceObjects(
      DeviceLinkMode::MixedObject, {"cube.o", "vec.o"}, "-", StringRef("/sdk"),
      [](SmallVectorImpl<StringRef> &args) {
        EXPECT_TRUE(llvm::is_contained(args, "-r"));
        EXPECT_TRUE(llvm::is_contained(args, "-L/sdk/tools/mssanitizer/lib64"));
        EXPECT_TRUE(llvm::is_contained(args, "-lsanitizer_stub_dav-c220-vec"));
        EXPECT_TRUE(llvm::is_contained(args, "-lsanitizer_stub_dav-c220-cube"));
        EXPECT_EQ(args[args.size() - 2], "cube.o");
        EXPECT_EQ(args.back(), "vec.o");
        return success();
      });
  EXPECT_TRUE(succeeded(result));
}

TEST_F(DeviceLinkerTest, InvalidRelocationCannotInvokeLinker) {
  bool invoked = false;
  auto result =
      linkDeviceObjects(DeviceLinkMode::Relocation, {"a", "b"}, object,
                        std::nullopt, [&](SmallVectorImpl<StringRef> &) {
                          invoked = true;
                          return success();
                        });
  EXPECT_TRUE(failed(result));
  EXPECT_FALSE(invoked);
  EXPECT_FALSE(sys::fs::exists(object));
}
} // namespace
