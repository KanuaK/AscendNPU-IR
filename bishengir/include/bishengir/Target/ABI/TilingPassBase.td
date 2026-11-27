//===-- Passes.td - Tiling ABI pass definitions ------*-tablegen-*-==//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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

#ifndef BISHENGIR_TARGET_ABI_TILING_PASS_BASE
#define BISHENGIR_TARGET_ABI_TILING_PASS_BASE
include "mlir/Pass/PassBase.td"

class NPU_PackTilingData<string creatorExpression> : Pass<"hfusion-pack-tiling-data", "::mlir::ModuleOp"> {
  let summary = "Pack dynamic tiling information into a struct.";
  let description = [{Pack the tiling information into a struct.}];
  let constructor = creatorExpression;
  let dependentDialects = ["::mlir::func::FuncDialect",
                           "::mlir::memref::MemRefDialect", "::mlir::hacc::HACCDialect",
                           "::mlir::LLVM::LLVMDialect", "::mlir::arith::ArithDialect",
                           "::mlir::scf::SCFDialect"];
  let options =
      [ListOption<
           "includeSymbols", "include-symbols", "std::string",
           "Comma separated list of symbols that should apply this "
           "transformation. "
           "If empty, the default behavior is to apply transformation to "
           "all functions.">,
       Option<"emitGetTilingStructSizeFunction",
              "emit-get-tiling-struct-size-function", "bool", "false",
              "When enabled, a host function that returns the number of i64 "
              "tiling data is emitted.">,
       Option<
           "packTilingKey", "pack-tiling-key", "bool", "true",
           "When enabled, the tiling key would also be packed into the tiling "
           "struct."
           "Otherwise, the tiling key is directly written to a pointer.">,
  ];
}

class NPU_ConstantizeTilingData<string creatorExpression>
    : Pass<"hfusion-constantize-tiling-data", "::mlir::ModuleOp"> {
  let summary = "Propagate constants between tiling and device function";
  let description = [{
    Propagate constants from calculate tiling to the device function.

    Modifications made:
      * Constant tiling data are inlined into the device function.
      * Constant tiling data are removed from the tiling function.
      * Constant tiling data are removed from the arguments of the device
        function. And the call sites are modifed accordingly.
      * Constant tiling data are removed from the callers of the device function,
        and the callers of the callers, and so on.

    Constraints/Assumptions:
      * For all the device functions sharing the same tiling function, the order
        of tiling data argument is exactly the same.
      * The tiling arguments in device function's input arguments has the exact
        same order as the return values of the tiling function.

    Input

    ```mlir
    func.func @tiling_func(%arg0: tensor<?x?xf16>) -> (i64, i64)
    attributes {hacc.function_kind = #hacc.function_kind<HOST>} {
      %ret0 = "some_calculation"() : () -> i64
      %ret1 = arith.constant 42: i64
      return %ret0, %ret1: i64, i64
    }

    func.func @device_kernel_tiling_0(%arg0: tensor<?x?xf16>,
                                     %arg1: i64 {hacc.tiling_data},
                                     %arg2: i64 {hacc.tiling_data}) -> tensor<?x?xf16>
    attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hacc.tiling_func = "tiling_func"} {
      "some_use"(%arg1) : (i64) -> ()
      "some_use"(%arg2) : (i64) -> ()
      %ret0 = "some_op"(%arg0) : (tensor<?x?xf16>) -> tensor<?x?xf16>
      return %ret0 : tensor<?x?xf16>
    }

    func.func @device_kernel_tiling_1(%arg0: tensor<?x?xf16>,
                                      %arg1: i64 {hacc.tiling_data},
                                      %arg2: i64 {hacc.tiling_data}) -> tensor<?x?xf16>
    attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hacc.tiling_func = "tiling_func"} {
      "some_use"(%arg1) : (i64) -> ()
      "some_use"(%arg2) : (i64) -> ()
      %ret0 = "some_op"(%arg0) : (tensor<?x?xf16>) -> tensor<?x?xf16>
      return %ret0 : tensor<?x?xf16>
    }

    func.func @main(%arg0: tensor<?x?xf16>,
                    %arg1: i64 {hacc.tiling_data},
                    %arg2: i64 {hacc.tiling_data}) -> tensor<?x?xf16>
    attributes {hacc.function_kind = #hacc.function_kind<HOST>} {
      %0 = arith.index_castui %arg1 : i64 to index
      %1 = scf.index_switch %0 -> tensor<?x?xf16>
      case 1 {
        %2 = func.call @device_kernel_tiling_1(%arg0, %arg1, %arg2) : (tensor<?x?xf16>, i64, i64) -> tensor<?x?xf16>
        scf.yield %2 : tensor<?x?xf16>
      }
      case 0 {
        %2 = func.call @device_kernel_tiling_0(%arg0, %arg1, %arg2): (tensor<?x?xf16>, i64, i64) -> tensor<?x?xf16>
        scf.yield %2 : tensor<?x?xf16>
      }
      default {
        %false = arith.constant false
        cf.assert %false, "Invalid tiling key"
        %2 = ub.poison : tensor<?x?xf16>
        scf.yield %2 : tensor<?x?xf16>
      }
      return % 1 : tensor < ? x ? xf16 >
    }
    ```

    Output

    ```mlir
    func.func @tiling_func(%arg0: tensor<?x?xf16>) -> (i64)
    attributes {hacc.function_kind = #hacc.function_kind<HOST>} {
      %ret0 = "some_calculation"() : () -> i64
      return %ret0: i64
    }

    func.func @device_kernel_tiling_0(%arg0: tensor<?x?xf16>,
                                      %arg1: i64 {hacc.tiling_data}) -> tensor<?x?xf16>
    attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hacc.tiling_func = "tiling_func"} {
      "some_use"(%arg1) : (i64) -> ()
      %arg2 = arith.constant 32 : i64
      "some_use"(%arg2) : (i64) -> ()
      %ret0 = "some_op"(%arg0) : (tensor<?x?xf16>) -> tensor<?x?xf16>
      return %ret0 : tensor<?x?xf16>
    }

    func.func @device_kernel_tiling_1(%arg0: tensor<?x?xf16>,
                                      %arg1: i64 {hacc.tiling_data}) -> tensor<?x?xf16>
    attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hacc.tiling_func = "tiling_func"} {
      "some_use"(%arg1) : (i64) -> ()
      %arg2 = arith.constant 32 : i64
      "some_use"(%arg2) : (i64) -> ()
      %ret0 = "some_op"(%arg0) : (tensor<?x?xf16>) -> tensor<?x?xf16>
      return %ret0 : tensor<?x?xf16>
    }

    func.func @main(%arg0: tensor<?x?xf16>,
                    %arg1: i64 {hacc.tiling_data}) -> tensor<?x?xf16>
    attributes {hacc.function_kind = #hacc.function_kind<HOST>} {
      %0 = arith.index_castui %arg1 : i64 to index
      %1 = scf.index_switch %0 -> tensor<?x?xf16>
      case 1 {
        %2 = func.call @device_kernel_tiling_1(%arg0, %arg1) : (tensor<?x?xf16>, i64) -> tensor<?x?xf16>
        scf.yield %2 : tensor<?x?xf16>
      }
      case 0 {
        %2 = func.call @device_kernel_tiling_0(%arg0, %arg1): (tensor<?x?xf16>, i64) -> tensor<?x?xf16>
        scf.yield %2 : tensor<?x?xf16>
      }
      default {
        %false = arith.constant false
        cf.assert %false, "Invalid tiling key"
        %2 = ub.poison : tensor<?x?xf16>
        scf.yield %2 : tensor <?x?xf16>
      }
      return %1 : tensor<?x?xf16>
    }
   ```
  }];
  let constructor = creatorExpression;
  let dependentDialects = ["::mlir::func::FuncDialect", "::mlir::arith::ArithDialect"];
}
#endif
