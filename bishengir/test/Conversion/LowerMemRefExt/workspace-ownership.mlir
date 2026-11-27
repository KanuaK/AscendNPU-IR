// RUN: bishengir-opt %s --hivm-insert-infer-workspace-size-func --hivm-insert-infer-workspace-size-func -split-input-file | FileCheck %s --check-prefix=HOST
// RUN: bishengir-opt %s --hivm-insert-infer-workspace-size-func --lower-memref-ext -split-input-file | FileCheck %s --check-prefix=DEVICE

// HOST-LABEL: @first_infer_workspace_shape_function
// HOST: arith.constant 256 : index
// HOST-LABEL: @second_infer_workspace_shape_function
// HOST: arith.constant 512 : index
// DEVICE-DAG: #[[$FIRST:[a-zA-Z0-9_]+]] = affine_map<(d0)[s0] -> (d0 * 256 + s0)>
// DEVICE-DAG: #[[$SECOND:[a-zA-Z0-9_]+]] = affine_map<(d0)[s0] -> (d0 * 512 + s0)>
// DEVICE-LABEL: func.func @first(
// DEVICE: affine.apply #[[$FIRST]]
// DEVICE-LABEL: func.func @second(
// DEVICE: affine.apply #[[$SECOND]]
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  func.func @first(%ws: memref<?xi8>) -> memref<256xi8> {
    %zero = arith.constant 0 : index
    %v = memref_ext.alloc_workspace() from %ws offset = [%zero] : from memref<?xi8> to memref<256xi8>
    return %v : memref<256xi8>
  }
  func.func @second(%ws: memref<?xi8>) -> memref<512xi8> {
    %zero = arith.constant 0 : index
    %v = memref_ext.alloc_workspace() from %ws offset = [%zero] : from memref<?xi8> to memref<512xi8>
    return %v : memref<512xi8>
  }
}

// -----

// HOST-LABEL: func.func @shared_query
// HOST: arith.constant 512 : index
// HOST-NOT: func.func @shared_query
// DEVICE: affine_map<(d0)[s0] -> (d0 * 512 + s0)>
// DEVICE-LABEL: func.func @small(
// DEVICE: memref.view
// DEVICE-LABEL: func.func @large(
// DEVICE: memref.view
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  func.func @small(%ws: memref<?xi8>) -> memref<256xi8> attributes {hacc.infer_workspace_shape_function = #hacc.infer_workspace_shape_function<@shared_query>} {
    %zero = arith.constant 0 : index
    %v = memref_ext.alloc_workspace() from %ws offset = [%zero] : from memref<?xi8> to memref<256xi8>
    return %v : memref<256xi8>
  }
  func.func @large(%ws: memref<?xi8>) -> memref<512xi8> attributes {hacc.infer_workspace_shape_function = #hacc.infer_workspace_shape_function<@shared_query>} {
    %zero = arith.constant 0 : index
    %v = memref_ext.alloc_workspace() from %ws offset = [%zero] : from memref<?xi8> to memref<512xi8>
    return %v : memref<512xi8>
  }
}

// -----

// Both split halves use the same first 64 bytes. Their private regions occupy
// [64,80) and [80,88). Walking AIC first must see the direct AIV allocation.
// HOST-LABEL: func.func @mixed_infer_workspace_shape_function
// HOST: arith.constant 88 : index
// HOST-LABEL: func.func @mixed_mix_aic
// HOST: arith.constant 64 : index
// HOST-LABEL: func.func @mixed_mix_aiv
// HOST: arith.constant 80 : index
// DEVICE: affine_map<(d0)[s0] -> (d0 * 88 + s0)>
// DEVICE-LABEL: func.func @mixed_mix_aic
// DEVICE-NOT: sub_workspace
// DEVICE: memref.view
// DEVICE-LABEL: func.func @mixed_mix_aiv
// DEVICE-NOT: sub_workspace
// DEVICE: memref.view
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @mixed_mix_aic(%ws: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %sub: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sub_workspace>}) -> memref<16xi8> attributes {hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix} {
    %zero = arith.constant 0 : index
    %direct = memref_ext.alloc_workspace() from %ws offset = [%zero] : from memref<?xi8> to memref<32xi8>
    %v = memref_ext.alloc_workspace() from %sub offset = [%zero] : from memref<?xi8> to memref<16xi8>
    return %v : memref<16xi8>
  }
  func.func @mixed_mix_aiv(%ws: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %sub: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sub_workspace>}) -> memref<8xi8> attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix} {
    %zero = arith.constant 0 : index
    %direct = memref_ext.alloc_workspace() from %ws offset = [%zero] : from memref<?xi8> to memref<64xi8>
    %v = memref_ext.alloc_workspace() from %sub offset = [%zero] : from memref<?xi8> to memref<8xi8>
    return %v : memref<8xi8>
  }
}

// -----

// HOST-LABEL: func.func @strided_infer_workspace_shape_function
// HOST: arith.constant 124 : index
// DEVICE-LABEL: func.func @strided(
// DEVICE: %[[FLAT:.*]] = memref.view {{.*}} to memref<31xf32>
// DEVICE: memref.reinterpret_cast %[[FLAT]] to offset: [0], sizes: [16], strides: [2]
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  func.func @strided(%ws: memref<?xi8>) -> memref<16xf32, strided<[2]>> {
    %zero = arith.constant 0 : index
    %v = memref_ext.alloc_workspace() from %ws offset = [%zero] : from memref<?xi8> to memref<16xf32, strided<[2]>>
    return %v : memref<16xf32, strided<[2]>>
  }
}
