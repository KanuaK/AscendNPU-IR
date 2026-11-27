// RUN: bishengir-opt %s -adapt-triton-kernel -split-input-file -verify-diagnostics | FileCheck %s

// CHECK-LABEL: func.func @kernel(
// CHECK-SAME: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>, test.alignment = 32 : i64},
// CHECK-SAME: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sync_block_lock>, test.keep})
func.func @kernel(%ws: memref<?xi8> {test.alignment = 32 : i64}, %lock: memref<?xi8> {test.keep})
    attributes {global_kernel, WorkspaceArgIdx = 0 : i64, SyncBlockLockArgIdx = 1 : i64} {
  return
}

// -----

// expected-error @+1 {{WorkspaceArgIdx must index a kernel argument}}
func.func @negative(%x: i32) attributes {global_kernel, WorkspaceArgIdx = -1 : i32} {
  return
}

// -----

// expected-error @+1 {{SyncBlockLockArgIdx must index a kernel argument}}
func.func @past_end(%x: i32) attributes {global_kernel, SyncBlockLockArgIdx = 1 : i64} {
  return
}

// -----

// expected-error @+1 {{workspace and sync-block lock must use distinct arguments}}
func.func @same_slot(%x: memref<?xi8>) attributes {global_kernel, WorkspaceArgIdx = 0 : i64, SyncBlockLockArgIdx = 0 : i64} {
  return
}
