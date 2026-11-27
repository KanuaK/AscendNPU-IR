// RUN: bishengir-opt %s -hivm-inject-block-sync -split-input-file -verify-diagnostics
// RUN: bishengir-opt %s -hivm-inject-sync -split-input-file -verify-diagnostics

module {
  func.func @nested_workspace(%cond: i1, %ffts: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>})
      attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<MIX>} {
    scf.if %cond {
      // expected-error @+1 {{MemAllocOp must have at least one address present}}
      memref_ext.alloc_workspace() : memref<16xi8>
    }
    return
  }
}

// -----

module {
  func.func @dynamic_offset(%ws: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %offset: index,
                           %ffts: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>})
      attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<MIX>} {
    memref_ext.alloc_workspace() from %ws offset = [%offset] : from memref<?xi8> to memref<16xi8>
    return
  }
}

// -----

module {
  func.func @unrepresentable_offset(%ws: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>},
                                   %ffts: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>})
      attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<MIX>} {
    %offset = arith.constant 1152921504606846976 : index
    // expected-error @+1 {{byte offset cannot be represented in bits}}
    memref_ext.alloc_workspace() from %ws offset = [%offset] : from memref<?xi8> to memref<16xi8>
    return
  }
}
