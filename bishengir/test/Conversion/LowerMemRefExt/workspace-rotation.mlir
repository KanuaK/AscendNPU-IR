// RUN: bishengir-opt %s --hivm-insert-infer-workspace-size-func --lower-memref-ext --split-input-file | FileCheck %s

// Each true branch selects that slot's offset. The counter is independent
// of the nonzero start and nonunit step of the source induction variable.
// CHECK-LABEL: func.func @four_slots(
// CHECK-DAG: %[[ZERO:[a-zA-Z0-9_]+]] = arith.constant 0 : index
// CHECK-DAG: %[[A:[a-zA-Z0-9_]+]] = arith.constant 8 : index
// CHECK-DAG: %[[B:[a-zA-Z0-9_]+]] = arith.constant 16 : index
// CHECK-DAG: %[[C:[a-zA-Z0-9_]+]] = arith.constant 24 : index
// CHECK: scf.for
// CHECK: arith.remui
// CHECK: %[[S1:.*]] = arith.select {{.*}}, %[[A]], %[[ZERO]]
// CHECK: %[[S2:.*]] = arith.select {{.*}}, %[[B]], %[[S1]]
// CHECK: %[[S3:.*]] = arith.select {{.*}}, %[[C]], %[[S2]]
// CHECK: affine.apply {{.*}}[%[[S3]]]
// CHECK: memref.view
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  func.func @four_slots(%ws: memref<?xi8>, %n: index, %value: i8) {
    %zero = arith.constant 0 : index
    %two = arith.constant 2 : index
    %four = arith.constant 4 : index
    %a = arith.constant 8 : index
    %b = arith.constant 16 : index
    %c = arith.constant 24 : index
    scf.for %iv = %two to %n step %four {
      %v = memref_ext.alloc_workspace() from %ws offset = [%zero, %a, %b, %c] : from memref<?xi8> to memref<8xi8>
      memref.store %value, %v[%zero] : memref<8xi8>
    }
    return
  }
}

// -----

// CHECK-LABEL: func.func @two_slots(
// CHECK-DAG: %[[BASE:[a-zA-Z0-9_]+]] = arith.constant 0 : index
// CHECK-DAG: %[[NEXT:[a-zA-Z0-9_]+]] = arith.constant 8 : index
// CHECK: scf.for
// CHECK: arith.remui
// CHECK: %[[ODD:.*]] = arith.index_cast {{.*}} : index to i1
// CHECK: arith.select %[[ODD]], %[[NEXT]], %[[BASE]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @two_slots(%ws: memref<?xi8>, %n: index, %value: i8) {
    %zero = arith.constant 0 : index
    %step = arith.constant 1 : index
    %a = arith.constant 8 : index
    scf.for %iv = %zero to %n step %step {
      %v = memref_ext.alloc_workspace() from %ws offset = [%zero, %a] : from memref<?xi8> to memref<8xi8>
      memref.store %value, %v[%zero] : memref<8xi8>
    }
    return
  }
}
