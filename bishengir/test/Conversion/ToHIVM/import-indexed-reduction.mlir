// RUN: bishengir-opt %s --import-standard-triton-kernel --convert-standard-to-hivm --split-input-file | FileCheck %s

// An older adapter emits (-inf, INT_MAX) fills for a nonempty Triton argmax.
// The initial value and index used by a comparison must both come from x/idx.
// CHECK-LABEL: func.func @legacy_argmax(
// CHECK-SAME: %[[X:[^:]+]]: tensor<16xf32>, %[[I:[^:]+]]: tensor<16xi32>
// CHECK: %[[ZERO:.*]] = arith.constant 0 : index
// CHECK: %[[VALUE:.*]] = tensor.extract %[[X]][%[[ZERO]]]
// CHECK: %[[INDEX:.*]] = tensor.extract %[[I]][%[[ZERO]]]
// CHECK: scf.for {{.*}} iter_args({{.*}} = %[[VALUE]], {{.*}} = %[[INDEX]])
func.func @legacy_argmax(%x: tensor<16xf32>, %idx: tensor<16xi32>) -> (tensor<f32>, tensor<i32>) attributes {global_kernel} {
  %ve = tensor.empty() : tensor<f32>
  %ie = tensor.empty() : tensor<i32>
  %inf = arith.constant 0xFF800000 : f32
  %max = arith.constant 2147483647 : i32
  %vf = linalg.fill ins(%inf : f32) outs(%ve : tensor<f32>) -> tensor<f32>
  %ifill = linalg.fill ins(%max : i32) outs(%ie : tensor<i32>) -> tensor<i32>
  %r:2 = linalg.reduce ins(%x, %idx : tensor<16xf32>, tensor<16xi32>)
      outs(%vf, %ifill : tensor<f32>, tensor<i32>) dimensions = [0]
      {reduce_mode = "max_with_index", tie_break_left = "true", unsigned_src = "false"}
      (%a: f32, %ai: i32, %b: f32, %bi: i32) {
        %greater = arith.cmpf ogt, %a, %b : f32
        %equal = arith.cmpf oeq, %a, %b : f32
        %left = arith.cmpi slt, %ai, %bi : i32
        %tie = arith.andi %equal, %left : i1
        %take = arith.ori %greater, %tie : i1
        %v = arith.select %take, %a, %b : f32
        %i = arith.select %take, %ai, %bi : i32
        linalg.yield %v, %i : f32, i32
      }
  return %r#0, %r#1 : tensor<f32>, tensor<i32>
}

// -----

// A supplied accumulator in a zero-trip reduction remains observable.
// CHECK-LABEL: func.func @zero_trip(
// CHECK-SAME: %{{[^:]+}}: tensor<0xf32>, %{{[^:]+}}: tensor<0xi32>, %[[V:[^:]+]]: tensor<f32>, %[[I:[^:]+]]: tensor<i32>
// CHECK: scf.for {{.*}} iter_args({{.*}} = %[[V]], {{.*}} = %[[I]])
func.func @zero_trip(%x: tensor<0xf32>, %idx: tensor<0xi32>, %v: tensor<f32>, %i: tensor<i32>) -> (tensor<f32>, tensor<i32>) attributes {global_kernel} {
  %r:2 = linalg.reduce ins(%x, %idx : tensor<0xf32>, tensor<0xi32>)
      outs(%v, %i : tensor<f32>, tensor<i32>) dimensions = [0]
      {reduce_mode = "max_with_index", tie_break_left = "true", unsigned_src = "false"}
      (%a: f32, %ai: i32, %b: f32, %bi: i32) {
        %take = arith.cmpf ogt, %a, %b : f32
        %value = arith.select %take, %a, %b : f32
        %index = arith.select %take, %ai, %bi : i32
        linalg.yield %value, %index : f32, i32
      }
  return %r#0, %r#1 : tensor<f32>, tensor<i32>
}

// -----

// The same adapter operation with dynamic extent has both contracts.
// CHECK-LABEL: func.func @dynamic_argmax(
// CHECK: %[[INITV:.*]] = hivm.hir.vbrc
// CHECK: %[[INITI:.*]] = hivm.hir.vbrc
// CHECK: scf.if
// CHECK: tensor.extract
// CHECK: tensor.extract
// CHECK: } else {
// CHECK: scf.yield %[[INITV]], %[[INITI]]
func.func @dynamic_argmax(%x: tensor<?xf32>, %idx: tensor<?xi32>) -> (tensor<f32>, tensor<i32>) attributes {global_kernel} {
  %ve = tensor.empty() : tensor<f32>
  %ie = tensor.empty() : tensor<i32>
  %inf = arith.constant 0xFF800000 : f32
  %max = arith.constant 2147483647 : i32
  %vf = linalg.fill ins(%inf : f32) outs(%ve : tensor<f32>) -> tensor<f32>
  %ifill = linalg.fill ins(%max : i32) outs(%ie : tensor<i32>) -> tensor<i32>
  %r:2 = linalg.reduce ins(%x, %idx : tensor<?xf32>, tensor<?xi32>)
      outs(%vf, %ifill : tensor<f32>, tensor<i32>) dimensions = [0]
      {reduce_mode = "max_with_index", tie_break_left = "true", unsigned_src = "false"}
      (%a: f32, %ai: i32, %b: f32, %bi: i32) {
        %greater = arith.cmpf ogt, %a, %b : f32
        %equal = arith.cmpf oeq, %a, %b : f32
        %left = arith.cmpi slt, %ai, %bi : i32
        %tie = arith.andi %equal, %left : i1
        %take = arith.ori %greater, %tie : i1
        %v = arith.select %take, %a, %b : f32
        %i = arith.select %take, %ai, %bi : i32
        linalg.yield %v, %i : f32, i32
      }
  return %r#0, %r#1 : tensor<f32>, tensor<i32>
}
