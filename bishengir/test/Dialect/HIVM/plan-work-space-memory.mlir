// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend910B1 -hivm-plan-memory="mem-plan-mode=global-work-space-plan" -split-input-file -verify-diagnostics | FileCheck %s --check-prefixes=CHECK,SEPARATE
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend910B1 -hivm-plan-memory="mem-plan-mode=global-work-space-plan enable-global-workspace-reuse=true" -split-input-file -verify-diagnostics | FileCheck %s --check-prefixes=CHECK,REUSE

// -----
module {
  func.func @test_mem_global_workspace_plan(%arg0: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>},
                                            %arg1: memref<128x16xf32> ,
                                            %arg2: memref<16x128xf32> ,
                                            %arg7: tensor<128x128xf32>)  -> tensor<128x128xf32>{
    %c0 = arith.constant 0 : index
    %c8192 = arith.constant 8192 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c16 = arith.constant 16 : index
    %c65536 = arith.constant 65536 : index
    %76 = bufferization.to_tensor %arg1 restrict writable : memref<128x16xf32>
    %77 = bufferization.to_tensor %arg2 restrict writable : memref<16x128xf32>

    %21 = tensor.empty() : tensor<128x16xf32>
    %22 = tensor.empty() : tensor<16x128xf32>
    %3 = hivm.hir.load ins(%76 : tensor<128x16xf32>) outs(%21 : tensor<128x16xf32>) -> tensor<128x16xf32>
    %5 = hivm.hir.load ins(%77 : tensor<16x128xf32>) outs(%22 : tensor<16x128xf32>) -> tensor<16x128xf32>
    %6 = tensor.empty() : tensor<128x128xf32>
    %7 = hivm.hir.mmadL1 {b_transpose} ins(%3, %5, %true, %c128, %c16, %c128 :
                          tensor<128x16xf32>, tensor<16x128xf32>, i1, index, index, index)
                          outs(%6 : tensor<128x128xf32>) -> tensor<128x128xf32>
    // CHECK: memref_ext.alloc_workspace() from %arg0 offset = [%c0] : from memref<?xi8> to memref<65536xi8>
    %reinterpret_cast_3 = memref_ext.alloc_workspace() from %arg0 : from memref<?xi8> to memref<65536xi8>
    %view_3 = memref.view %reinterpret_cast_3[%c0][] : memref<65536xi8> to memref<128x128xf32>
    %8 = bufferization.to_tensor %view_3 restrict writable : memref<128x128xf32>
    %9 = hivm.hir.fixpipe {enable_nz2nd, pre_quant = #hivm.fixpipe_pre_quant_mode<NO_QUANT>,
                           pre_relu = #hivm.fixpipe_pre_relu_mode<NO_RELU>}
                           ins(%7 : tensor<128x128xf32>) outs(%8 : tensor<128x128xf32>) -> tensor<128x128xf32>

    %44:1 = scf.for %arg20 = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%arg21 = %9) -> (tensor<128x128xf32>)  : i32 {
    // CHECK: memref_ext.alloc_workspace() from %arg0 offset = [%c0] : from memref<?xi8> to memref<65536xi8>
    %10 = memref_ext.alloc_workspace() from %arg0 : from memref<?xi8> to memref<65536xi8>
    %view_4 = memref.view %10[%c0][] : memref<65536xi8> to memref<128x128xf32>
    %11 = bufferization.to_tensor %view_4 restrict writable : memref<128x128xf32>
    %23 = tensor.empty() : tensor<128x128xf32>
    %13 = hivm.hir.store ins(%23 : tensor<128x128xf32>) outs(%11 : tensor<128x128xf32>) -> tensor<128x128xf32>
    scf.yield %13 : tensor<128x128xf32>
    }
    %24 = tensor.empty() : tensor<128x128xf32>
    %25 = hivm.hir.load ins(%44#0 : tensor<128x128xf32>) outs(%24 : tensor<128x128xf32>) -> tensor<128x128xf32>

    return %25 : tensor<128x128xf32>
  }
}

// -----
module {
  // CHECK-NOT-LABEL: func.func @test_mem_global_workspace_without_load
  func.func @test_mem_global_workspace_without_load(%arg0: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>},
                                                    %arg1: memref<1xi32>) {
    // expected-error@+1 {{'memref_ext.alloc_workspace' op error: read before first write}}
    %0 = memref_ext.alloc_workspace() from %arg0 : from memref<?xi8> to memref<1xi32>
    hivm.hir.store ins(%0 : memref<1xi32>) outs(%arg1 : memref<1xi32>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  // EXPECTED: Pass succeeds
  func.func @test_mem_global_workspace_without_load(%arg0: tensor<16x16x16xf16>) -> tensor<16x16x16xf16> {
    %alloc = memref.alloc() : memref<16x16x16xf16, #hivm.address_space<ub>>
    annotation.mark %alloc {mem_unique} : memref<16x16x16xf16, #hivm.address_space<ub>>
    %0 = memref.memory_space_cast %alloc : memref<16x16x16xf16, #hivm.address_space<ub>> to memref<16x16x16xf16>
    %1 = bufferization.to_tensor %0 restrict writable : memref<16x16x16xf16>
    %2 = hivm.hir.load ins(%arg0 : tensor<16x16x16xf16>) outs (%1: tensor<16x16x16xf16>) -> tensor<16x16x16xf16>
    return %1 : tensor<16x16x16xf16>
  }
}

// -----

module {
  // CHECK-LABEL: func.func @test_workspace_reuse_32b_non_overlapping
  func.func @test_workspace_reuse_32b_non_overlapping(
      %arg0: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>},
      %src: memref<4xi32>,
      %dst: memref<4xi32>) {
    // CHECK-DAG: %[[C0:.*]] = arith.constant 0 : index
    // SEPARATE-DAG: %[[C32:.*]] = arith.constant 32 : index
    // CHECK: memref_ext.alloc_workspace() from %arg0 offset = [%[[C0]]] : from memref<?xi8> to memref<4xi32>
    %ws0 = memref_ext.alloc_workspace() from %arg0 : from memref<?xi8> to memref<4xi32>
    hivm.hir.store ins(%src : memref<4xi32>) outs(%ws0 : memref<4xi32>)
    hivm.hir.load ins(%ws0 : memref<4xi32>) outs(%dst : memref<4xi32>)
    // REUSE: memref_ext.alloc_workspace() from %arg0 offset = [%[[C0]]] : from memref<?xi8> to memref<4xi32>
    // SEPARATE: memref_ext.alloc_workspace() from %arg0 offset = [%[[C32]]] : from memref<?xi8> to memref<4xi32>
    %ws1 = memref_ext.alloc_workspace() from %arg0 : from memref<?xi8> to memref<4xi32>
    hivm.hir.store ins(%src : memref<4xi32>) outs(%ws1 : memref<4xi32>)
    hivm.hir.load ins(%ws1 : memref<4xi32>) outs(%dst : memref<4xi32>)
    return
  }
}

// -----

module {
  // CHECK-LABEL: func.func @test_workspace_overlap_32b_aligned
  func.func @test_workspace_overlap_32b_aligned(
      %arg0: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>},
      %src: memref<4xi32>,
      %dst: memref<4xi32>) {
    // CHECK-DAG: %[[C0:.*]] = arith.constant 0 : index
    // CHECK-DAG: %[[C32:.*]] = arith.constant 32 : index
    // CHECK: memref_ext.alloc_workspace() from %arg0 offset = [%[[C0]]] : from memref<?xi8> to memref<4xi32>
    %ws0 = memref_ext.alloc_workspace() from %arg0 : from memref<?xi8> to memref<4xi32>
    // CHECK: memref_ext.alloc_workspace() from %arg0 offset = [%[[C32]]] : from memref<?xi8> to memref<4xi32>
    %ws1 = memref_ext.alloc_workspace() from %arg0 : from memref<?xi8> to memref<4xi32>
    hivm.hir.store ins(%src : memref<4xi32>) outs(%ws0 : memref<4xi32>)
    hivm.hir.store ins(%src : memref<4xi32>) outs(%ws1 : memref<4xi32>)
    hivm.hir.load ins(%ws0 : memref<4xi32>) outs(%dst : memref<4xi32>)
    hivm.hir.load ins(%ws1 : memref<4xi32>) outs(%dst : memref<4xi32>)
    return
  }
}

// -----

func.func @unknown_workspace_span_in_a_loop(%n: index, %workspace: memref<?xi8>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    // expected-error @below {{cannot determine a static storage span}}
    %buffer = memref_ext.alloc_workspace(%n) from %workspace : from memref<?xi8> to memref<?xi8>
  }
  return
}

// -----

// CHECK-LABEL: func.func @workspace_or_ordinary_allocation
// CHECK: memref.alloc() : memref<16xi8>
// CHECK: memref_ext.alloc_workspace() from {{.*}} offset = [{{.*}}]
func.func @workspace_or_ordinary_allocation(
    %workspace: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>},
    %take: i1, %value: i8) -> i8 {
  %local = memref.alloc() : memref<16xi8>
  %ws = memref_ext.alloc_workspace() from %workspace : from memref<?xi8> to memref<16xi8>
  %zero = arith.constant 0 : index
  memref.store %value, %ws[%zero] : memref<16xi8>
  memref.store %value, %local[%zero] : memref<16xi8>
  %chosen = scf.if %take -> (memref<16xi8>) {
    scf.yield %local : memref<16xi8>
  } else {
    scf.yield %ws : memref<16xi8>
  }
  %result = memref.load %chosen[%zero] : memref<16xi8>
  return %result : i8
}

// -----

// CHECK-LABEL: func.func @old_carry_read_after_write
// CHECK-DAG: %[[BASE:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[OTHER:.*]] = arith.constant 32 : index
// CHECK: memref_ext.alloc_workspace() from %arg0 offset = [%[[BASE]]]
// CHECK: memref_ext.alloc_workspace() from %arg0 offset = [%[[OTHER]]]
func.func @old_carry_read_after_write(%ws: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>},
    %x: tensor<4xf32>, %y: tensor<4xf32>, %n: index) -> (tensor<4xf32>, tensor<4xf32>) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %seed = memref_ext.alloc_workspace() from %ws : from memref<?xi8> to memref<4xf32>
  %view = bufferization.to_tensor %seed restrict writable : memref<4xf32>
  %initial = hivm.hir.store ins(%x : tensor<4xf32>) outs(%view : tensor<4xf32>) -> tensor<4xf32>
  %selected:2 = scf.for %i = %zero to %n step %one
      iter_args(%carry = %initial, %prior = %x) -> (tensor<4xf32>, tensor<4xf32>) {
    %next = memref_ext.alloc_workspace() from %ws : from memref<?xi8> to memref<4xf32>
    %dst = bufferization.to_tensor %next restrict writable : memref<4xf32>
    %written = hivm.hir.store ins(%y : tensor<4xf32>) outs(%dst : tensor<4xf32>) -> tensor<4xf32>
    scf.yield %written, %carry : tensor<4xf32>, tensor<4xf32>
  }
  return %selected#0, %selected#1 : tensor<4xf32>, tensor<4xf32>
}

// -----

// CHECK-LABEL: func.func @initial_view_escapes
// CHECK-DAG: %[[BASE:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[OTHER:.*]] = arith.constant 32 : index
// CHECK: memref_ext.alloc_workspace() from %arg0 offset = [%[[BASE]]]
// CHECK: memref_ext.alloc_workspace() from %arg0 offset = [%[[OTHER]]]
func.func @initial_view_escapes(%ws: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>},
    %x: tensor<4xf32>, %y: tensor<4xf32>, %n: index) -> (tensor<4xf32>, tensor<4xf32>) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %seed = memref_ext.alloc_workspace() from %ws : from memref<?xi8> to memref<4xf32>
  %view = bufferization.to_tensor %seed restrict writable : memref<4xf32>
  %initial = hivm.hir.store ins(%x : tensor<4xf32>) outs(%view : tensor<4xf32>) -> tensor<4xf32>
  %selected:2 = scf.for %i = %zero to %n step %one
      iter_args(%carry = %initial, %prior = %x) -> (tensor<4xf32>, tensor<4xf32>) {
    %next = memref_ext.alloc_workspace() from %ws : from memref<?xi8> to memref<4xf32>
    %dst = bufferization.to_tensor %next restrict writable : memref<4xf32>
    %written = hivm.hir.store ins(%y : tensor<4xf32>) outs(%dst : tensor<4xf32>) -> tensor<4xf32>
    scf.yield %written, %prior : tensor<4xf32>, tensor<4xf32>
  }
  return %selected#0, %initial : tensor<4xf32>, tensor<4xf32>
}
