// RUN: bishengir-opt %s --convert-standard-to-hivm --split-input-file | FileCheck %s

// A non-neutral accumulator must participate exactly once in each row.
// CHECK-LABEL: func.func @non_neutral(
// CHECK-SAME: %[[SRC:[^:]+]]: tensor<2x?xf32>, %[[INIT:[^:]+]]: tensor<2xf32>
// CHECK: scf.for {{.*}} iter_args({{.*}} = %[[INIT]])
// CHECK: scf.for {{.*}} iter_args(%[[CARRIED:.*]] =
// CHECK: tensor.extract %[[SRC]]
// CHECK: tensor.extract %[[CARRIED]]
// CHECK: arith.addf
// CHECK: tensor.insert
func.func @non_neutral(%x: tensor<2x?xf32>, %init: tensor<2xf32>) -> tensor<2xf32> {
  %r = linalg.reduce ins(%x : tensor<2x?xf32>) outs(%init : tensor<2xf32>) dimensions = [1]
    (%in: f32, %acc: f32) {
      %sum = arith.addf %in, %acc : f32
      linalg.yield %sum : f32
    }
  return %r : tensor<2xf32>
}

// -----

// CHECK-LABEL: func.func @empty(
// CHECK-SAME: %{{[^:]+}}: tensor<0xi32>, %[[INIT:[^:]+]]: tensor<i32>
// CHECK-NEXT: return %[[INIT]]
func.func @empty(%x: tensor<0xi32>, %init: tensor<i32>) -> tensor<i32> {
  %r = linalg.reduce ins(%x : tensor<0xi32>) outs(%init : tensor<i32>) dimensions = [0]
    (%in: i32, %acc: i32) {
      %sum = arith.addi %in, %acc : i32
      linalg.yield %sum : i32
    }
  return %r : tensor<i32>
}

// -----

// The first value and supplied index come from the inputs, including when
// the indices do not start at zero. A zero-length dynamic input has no reads.
// CHECK-LABEL: func.func @indexed(
// CHECK-SAME: %[[X:[^:]+]]: tensor<?xf32>, %[[I:[^:]+]]: tensor<?xi32>
// CHECK: %[[ZERO:.*]] = arith.constant 0 : index
// CHECK: %[[ONE:.*]] = arith.constant 1 : index
// CHECK: scf.if
// CHECK: %[[V:.*]] = tensor.extract %[[X]][%[[ZERO]]]
// CHECK: %[[IDX:.*]] = tensor.extract %[[I]][%[[ZERO]]]
// CHECK: scf.for {{.*}} = %[[ONE]] to {{.*}} iter_args({{.*}} = %[[V]], {{.*}} = %[[IDX]])
// CHECK: arith.cmpf ogt
// CHECK: arith.select
// CHECK: } else {
func.func @indexed(%x: tensor<?xf32>, %indices: tensor<?xi32>) -> (tensor<f32>, tensor<i32>) {
  %v = tensor.empty() : tensor<f32>
  %i = tensor.empty() : tensor<i32>
  %r:2 = linalg.reduce ins(%x, %indices : tensor<?xf32>, tensor<?xi32>)
      outs(%v, %i : tensor<f32>, tensor<i32>) dimensions = [0]
      {reduce_mode = "max_with_index", tie_break_left = "false", unsigned_src = "false"}
      (%a: f32, %ai: i32, %b: f32, %bi: i32) {
        %take = arith.cmpf ogt, %a, %b : f32
        %next = arith.select %take, %a, %b : f32
        %index = arith.select %take, %ai, %bi : i32
        linalg.yield %next, %index : f32, i32
      }
  return %r#0, %r#1 : tensor<f32>, tensor<i32>
}
