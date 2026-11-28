//===- TilingTest.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Target/ABI/Tiling.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Target/ABI/TilingCallSites.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "gtest/gtest.h"

using namespace mlir;
namespace {
class TilingABI : public testing::Test {
protected:
  TilingABI() {
    registry.insert<hacc::HACCDialect, func::FuncDialect, arith::ArithDialect,
                    memref::MemRefDialect>();
    hacc::func_ext::registerHACCDialectExtension(registry);
    context.appendDialectRegistry(registry);
  }
  DialectRegistry registry;
  MLIRContext context;
};

TEST_F(TilingABI, HostStoresAndDeviceLoadsShareTheSamePackedType) {
  constexpr StringLiteral ir = R"mlir(
    module {
      func.func @tile(%n: i64) -> (i64 {hacc.arg_type = #hacc.arg_type<tiling_key>},
                                   i64 {hacc.arg_type = #hacc.arg_type<tiling_data>})
          attributes {hacc.function_kind = #hacc.function_kind<HOST>,
                      hacc.host_func_type = #hacc.host_func_type<tiling_function>} {
        %data = arith.addi %n, %n : i64
        return %n, %data : i64, i64
      }
      func.func @kernel(%key: i64 {hacc.arg_type = #hacc.arg_type<tiling_key>},
                        %data: i64 {hacc.arg_type = #hacc.arg_type<tiling_data>}) -> i64
          attributes {hacc.tiling_function = #hacc.tiling_function<@tile>} {
        %r = arith.addi %key, %data : i64
        return %r : i64
      }
      func.func @kernel_tail(%key: i64 {hacc.arg_type = #hacc.arg_type<tiling_key>},
                             %data: i64 {hacc.arg_type = #hacc.arg_type<tiling_data>}) -> i64
          attributes {hacc.tiling_function = #hacc.tiling_function<@tile>} {
        return %data : i64
      }
    }
  )mlir";
  PassManager pm(&context);
  bishengir::abi::PackTilingDataOptions options;
  options.emitGetTilingStructSizeFunction = true;
  pm.addPass(bishengir::abi::createPackTilingDataPass(options));
  for (int run = 0; run < 3; ++run) {
    auto module = parseSourceString<ModuleOp>(ir, &context);
    ASSERT_TRUE(module);
    if (run == 2)
      ASSERT_TRUE(succeeded(bishengir::abi::packTilingData(*module, options)));
    else
      ASSERT_TRUE(succeeded(pm.run(*module)));
    ASSERT_TRUE(succeeded(verify(*module)));
    auto tile = module->lookupSymbol<func::FuncOp>("tile");
    auto kernel = module->lookupSymbol<func::FuncOp>("kernel");
    ASSERT_TRUE(tile && kernel);
    ASSERT_EQ(tile.getNumResults(), 0u);
    ASSERT_EQ(tile.getNumArguments(), 2u);
    ASSERT_EQ(kernel.getNumArguments(), 1u);
    auto type = MemRefType::get({2}, IntegerType::get(&context, 64));
    EXPECT_EQ(tile.getArgument(1).getType(), type);
    EXPECT_EQ(kernel.getArgument(0).getType(), type);
    auto tail = module->lookupSymbol<func::FuncOp>("kernel_tail");
    ASSERT_TRUE(tail);
    auto symbol = kernel->getAttrOfType<hacc::GetTilingStructSizeFunctionAttr>(
        hacc::GetTilingStructSizeFunctionAttr::name);
    ASSERT_TRUE(symbol);
    EXPECT_EQ(tail->getAttr(hacc::GetTilingStructSizeFunctionAttr::name),
              symbol);
    auto callback = module->lookupSymbol<func::FuncOp>(symbol.getFuncNameStr());
    ASSERT_TRUE(callback);
    auto count = cast<func::ReturnOp>(callback.front().getTerminator())
                     .getOperand(0)
                     .getDefiningOp<arith::ConstantIntOp>();
    ASSERT_TRUE(count);
    EXPECT_EQ(count.value(), 2);
    SmallVector<int64_t> stores, loads;
    tile.walk([&](memref::StoreOp store) {
      EXPECT_EQ(store.getMemRef(), tile.getArgument(1));
      auto index =
          store.getIndices().front().getDefiningOp<arith::ConstantIndexOp>();
      ASSERT_TRUE(index);
      stores.push_back(index.value());
    });
    kernel.walk([&](memref::LoadOp load) {
      EXPECT_EQ(load.getMemRef(), kernel.getArgument(0));
      auto index =
          load.getIndices().front().getDefiningOp<arith::ConstantIndexOp>();
      ASSERT_TRUE(index);
      loads.push_back(index.value());
    });
    llvm::sort(stores);
    llvm::sort(loads);
    EXPECT_EQ(stores, (SmallVector<int64_t>{0, 1}));
    EXPECT_EQ(loads, stores);
  }
}

TEST_F(TilingABI, ConstantTilingDataUsesEachCallersOwnArgumentPosition) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @tile(%key: i64) -> (i64 {hacc.arg_type = #hacc.arg_type<tiling_key>},
                                     i64 {hacc.arg_type = #hacc.arg_type<tiling_data>}) {
        %data = arith.constant 37 : i64
        return %key, %data : i64, i64
      }
      func.func @kernel(%key: i64 {hacc.arg_type = #hacc.arg_type<tiling_key>},
                        %data: i64 {hacc.arg_type = #hacc.arg_type<tiling_data>}) -> i64
          attributes {hacc.tiling_function = #hacc.tiling_function<@tile>} {
        %r = arith.addi %key, %data : i64
        return %r : i64
      }
      func.func @host(%n: i64) -> i64 {
        %key, %data = func.call @tile(%n) : (i64) -> (i64, i64)
        %r = arith.addi %key, %data : i64
        return %r : i64
      }
      func.func @forward_and_use(%key: i64, %host_data: i64) -> i64 {
        %r = func.call @kernel(%key, %host_data) : (i64, i64) -> i64
        %v = arith.addi %r, %host_data : i64
        return %v : i64
      }
      func.func @left(%key: i64, %data: i64) -> i64 {
        %r = func.call @kernel(%key, %data) : (i64, i64) -> i64
        return %r : i64
      }
      func.func @right(%data: i64, %key: i64, %bias: i64) -> i64 {
        %r = func.call @kernel(%key, %data) : (i64, i64) -> i64
        %v = arith.addi %r, %bias : i64
        return %v : i64
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  PassManager pm(&context);
  pm.addPass(bishengir::abi::createConstantizeTilingDataPass());
  ASSERT_TRUE(succeeded(pm.run(*module)));
  ASSERT_TRUE(succeeded(verify(*module)));
  EXPECT_EQ(module->lookupSymbol<func::FuncOp>("tile").getNumResults(), 1u);
  EXPECT_EQ(module->lookupSymbol<func::FuncOp>("kernel").getNumArguments(), 1u);
  auto host = module->lookupSymbol<func::FuncOp>("host");
  ASSERT_TRUE(host);
  auto adds = host.getOps<arith::AddIOp>();
  ASSERT_TRUE(llvm::hasSingleElement(adds));
  auto hostConstant =
      (*adds.begin()).getRhs().getDefiningOp<arith::ConstantIntOp>();
  ASSERT_TRUE(hostConstant);
  EXPECT_EQ(hostConstant.value(), 37);
  auto live = module->lookupSymbol<func::FuncOp>("forward_and_use");
  ASSERT_TRUE(live);
  ASSERT_EQ(live.getNumArguments(), 2u);
  auto uses = live.getOps<arith::AddIOp>();
  ASSERT_TRUE(llvm::hasSingleElement(uses));
  EXPECT_EQ((*uses.begin()).getRhs(), live.getArgument(1));
  for (StringRef name : {"left", "right"}) {
    auto fn = module->lookupSymbol<func::FuncOp>(name);
    ASSERT_TRUE(fn);
    ASSERT_EQ(fn.getNumArguments(), name == "left" ? 1u : 2u);
    auto calls = fn.getOps<func::CallOp>();
    ASSERT_TRUE(llvm::hasSingleElement(calls));
    auto call = *calls.begin();
    ASSERT_EQ(call.getNumOperands(), 1u);
    EXPECT_EQ(call.getOperand(0), fn.getArgument(0));
  }
}

TEST_F(TilingABI, PrepackedCallbackKeepsTheKernelNameAndFullWidthCount) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    func.func @a_tiling_function_v2_tiling_function(%buf: memref<4294967297xi64> {hacc.arg_type = #hacc.arg_type<tiling_struct>})
        attributes {hacc.function_kind = #hacc.function_kind<HOST>, hacc.host_func_type = #hacc.host_func_type<tiling_function>} { return }
    func.func @kernel(%buf: memref<4294967297xi64> {hacc.arg_type = #hacc.arg_type<tiling_struct>})
        attributes {hacc.tiling_function = #hacc.tiling_function<@a_tiling_function_v2_tiling_function>} { return }
    )mlir",
                                            &context);
  ASSERT_TRUE(module);
  bishengir::abi::PackTilingDataOptions options;
  options.emitGetTilingStructSizeFunction = true;
  PassManager pm(&context);
  pm.addPass(bishengir::abi::createPackTilingDataPass(options));
  ASSERT_TRUE(succeeded(pm.run(*module)));
  auto callback = module->lookupSymbol<func::FuncOp>(
      "a_tiling_function_v2_get_tiling_struct_size_function");
  ASSERT_TRUE(callback);
  auto count = cast<func::ReturnOp>(callback.front().getTerminator())
                   .getOperand(0)
                   .getDefiningOp<arith::ConstantIntOp>();
  ASSERT_TRUE(count);
  EXPECT_EQ(count.value(), 4294967297LL);
}

TEST_F(TilingABI, DynamicPrepackedSizeNeedsAStaticCallbackContract) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    func.func @tile(%buf: memref<?xi64> {hacc.arg_type = #hacc.arg_type<tiling_struct>})
        attributes {hacc.function_kind = #hacc.function_kind<HOST>, hacc.host_func_type = #hacc.host_func_type<tiling_function>} { return }
    func.func @kernel(%buf: memref<?xi64> {hacc.arg_type = #hacc.arg_type<tiling_struct>})
        attributes {hacc.tiling_function = #hacc.tiling_function<@tile>} { return }
    )mlir",
                                            &context);
  ASSERT_TRUE(module);
  bishengir::abi::PackTilingDataOptions options;
  ASSERT_TRUE(succeeded(bishengir::abi::packTilingData(*module, options)));
  options.emitGetTilingStructSizeFunction = true;
  bool diagnosed = false;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic &d) {
    diagnosed |=
        d.str().find("static rank-one i64 memref") != std::string::npos;
    return success();
  });
  EXPECT_TRUE(failed(bishengir::abi::packTilingData(*module, options)));
  EXPECT_TRUE(diagnosed);
}

TEST_F(TilingABI, EmptyDispatchCaseReportsMissingDeviceCall) {
  context.getOrLoadDialect<scf::SCFDialect>();
  context.getOrLoadDialect<annotation::AnnotationDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    func.func @tile(%n: i64) -> (i64 {hacc.arg_type = #hacc.arg_type<tiling_key>})
        attributes {hacc.function_kind = #hacc.function_kind<HOST>, hacc.host_func_type = #hacc.host_func_type<tiling_function>} {
      return %n : i64
    }
    func.func @dispatch(%key: index, %fallback: tensor<1xf32>) -> tensor<1xf32> {
      %r = scf.index_switch %key -> tensor<1xf32>
      case 0 { scf.yield %fallback : tensor<1xf32> }
      default { scf.yield %fallback : tensor<1xf32> }
      annotation.mark %r {hacc.tiling_function = #hacc.tiling_function<@tile>} : tensor<1xf32>
      return %r : tensor<1xf32>
    }
    )mlir",
                                            &context);
  ASSERT_TRUE(module);
  bool diagnosed = false;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic &d) {
    diagnosed |= d.str().find("tiling case must call a device function") !=
                 std::string::npos;
    return success();
  });
  EXPECT_TRUE(failed(bishengir::abi::packTilingData(*module, {})));
  EXPECT_TRUE(diagnosed);
}

TEST_F(TilingABI, AddressTakenFunctionDoesNotPublishPartialCallerInfo) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    func.func private @callee(i64)
    func.func @user(%arg: i64) {
      func.call @callee(%arg) : (i64) -> ()
      %fn = func.constant @callee : (i64) -> ()
      return
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  auto callee = module->lookupSymbol<func::FuncOp>("callee");
  DenseMap<func::FuncOp, bishengir::abi::tiling::CallerInfo> callers;
  bool diagnosed = false;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic &d) {
    diagnosed |= d.str().find("direct call") != std::string::npos;
    return success();
  });
  EXPECT_TRUE(
      failed(bishengir::abi::tiling::getCallerInfo(callee, *module, callers)));
  EXPECT_TRUE(diagnosed);
  EXPECT_TRUE(callers.empty());
}
} // namespace
