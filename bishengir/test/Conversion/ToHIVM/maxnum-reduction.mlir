// RUN: bishengir-opt %s --convert-standard-to-hivm --split-input-file | FileCheck %s

// With a known -infinity initial value, replacing NaNs by -infinity is
// equivalent even when all the elements are NaN. All three operations belong
// to the register target's vector lowering.
// CHECK-LABEL: func.func @max_with_identity(
// CHECK: %[[NAN:.*]] = hivm.hir.visnan
// CHECK: %[[SOURCES:.*]] = hivm.hir.vsel ins(%[[NAN]],
// CHECK: hivm.hir.vreduce <max> ins(%[[SOURCES]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @max_with_identity(%x: tensor<4x32xf32>) -> tensor<4xf32> {
    %inf = arith.constant 0xFF800000 : f32
    %empty = tensor.empty() : tensor<4xf32>
    %init = linalg.fill ins(%inf : f32) outs(%empty : tensor<4xf32>) -> tensor<4xf32>
    %r = linalg.reduce { arith.maxnumf } ins(%x : tensor<4x32xf32>) outs(%init : tensor<4xf32>) dimensions = [1]
    return %r : tensor<4xf32>
  }
}

// -----

// A caller-supplied initial value can itself be NaN. Keeping the scalar
// combiner preserves both it and the original zero-trip behavior.
// CHECK-LABEL: func.func @max_with_argument(
// CHECK-NOT: hivm.hir.vreduce
// CHECK: arith.maxnumf
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @max_with_argument(%x: tensor<4x32xf32>, %init: tensor<4xf32>) -> tensor<4xf32> {
    %r = linalg.reduce { arith.maxnumf } ins(%x : tensor<4x32xf32>) outs(%init : tensor<4xf32>) dimensions = [1]
    return %r : tensor<4xf32>
  }
}
