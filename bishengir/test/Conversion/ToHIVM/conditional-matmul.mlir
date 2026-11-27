// RUN: bishengir-opt %s --convert-hfusion-to-hivm="mm-map-mode=macro_instr" | FileCheck %s

// A skipped first iteration can forward the original accumulator. The matrix
// operation must read it when it eventually executes.
// CHECK-LABEL: func.func @conditional_update(
// CHECK: %[[FILLED:.*]] = hivm.hir.vbrc
// CHECK: scf.for {{.*}} iter_args(%[[ACC:.*]] = %[[FILLED]])
// CHECK: scf.if
// CHECK: %[[NO_INIT:[a-zA-Z0-9_]+]] = arith.constant false
// CHECK: hivm.hir.mmadL1 ins({{.*}}, %[[NO_INIT]],
// CHECK-SAME: outs(%[[ACC]]
func.func @conditional_update(%a: tensor<16x16xf16>, %b: tensor<16x16xf16>,
                              %skip: index) -> tensor<16x16xf32> {
  %r = scope.scope : () -> tensor<16x16xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<16x16xf32>
    %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
    %acc = scf.for %iv = %c0 to %c2 step %c1 iter_args(%old = %init) -> tensor<16x16xf32> {
      %execute = arith.cmpi ne, %iv, %skip : index
      %val = scf.if %execute -> tensor<16x16xf32> {
        %mm = linalg.matmul ins(%a, %b : tensor<16x16xf16>, tensor<16x16xf16>)
            outs(%old : tensor<16x16xf32>) -> tensor<16x16xf32>
        scf.yield %mm : tensor<16x16xf32>
      } else {
        scf.yield %old : tensor<16x16xf32>
      }
      scf.yield %val : tensor<16x16xf32>
    }
    scope.return %acc : tensor<16x16xf32>
  } {hivm.tcore_type = #hivm.tcore_type<CUBE>}
  return %r : tensor<16x16xf32>
}
