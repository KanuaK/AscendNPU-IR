// RUN: bishengir-opt %s -hivm-inject-block-sync -split-input-file -verify-diagnostics

module {
  // expected-error @+1 {{MIX block synchronization requires an FFTS base address argument}}
  func.func @missing_ffts() attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<MIX>, hivm.sync_at_compute_users} {
    return
  }
}

// -----

module {
  func.func private @unclassified()
  func.func @missing_callee_core(%ffts: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>})
      attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<MIX>, hivm.sync_at_compute_users} {
    // expected-error @+1 {{Failed to query core type of this op}}
    func.call @unclassified() : () -> ()
    return
  }
}
