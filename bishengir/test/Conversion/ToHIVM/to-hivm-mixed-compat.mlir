// RUN: bishengir-opt -convert-hfusion-to-hivm="mm-map-mode=macro_instr is-enable-ubuf-saving=true is-disable-size-align-for-cast=true" %s -split-input-file -verify-diagnostics | FileCheck %s

// Mixed standard Linalg + legacy HFusion module on memory-based target:
// - Standard matmul lowers in MacroInstruction mode (in-place accumulation).
// - Legacy hfusion.matmul_mx remains untouched on memory-based target.
// - Legacy pass flags propagate to device func but skip host func.
module attributes {hacc.target = #hacc.target<"Ascend910_9391">} {
  // CHECK-LABEL: func.func @host_untouched
  // CHECK-NOT: hivm.enable_saving_ub
  // CHECK-NOT: hivm.disable_size_align_for_cast
  func.func @host_untouched() attributes {hacc.function_kind = #hacc.function_kind<HOST>} {
    return
  }

  // CHECK-LABEL: func.func @mixed_membase_flags_and_matmul_mx
  // CHECK-SAME: hivm.disable_size_align_for_cast
  // CHECK-SAME: hivm.enable_saving_ub
  // CHECK: %[[FALSE:.*]] = arith.constant false
  // CHECK: hivm.hir.mmadL1 ins({{.*}}, %[[FALSE]],
  // CHECK: hivm.hir.vreduce <min_with_index_right> ins({{.*}}) indices({{.*}}) outs(
  // CHECK: hfusion.matmul_mx
  func.func @mixed_membase_flags_and_matmul_mx(
      %a: tensor<16x32xf16>, %b: tensor<32x64xf16>, %acc: tensor<16x64xf32>,
      %rsrc: tensor<32x16xf32>, %ridx: tensor<32x16xi32>,
      %ma: tensor<4x8xf8E5M2>, %mb: tensor<8x16xf8E5M2>,
      %sa: tensor<4x1xi8>, %sb: tensor<16x1xi8>)
      -> (tensor<16x64xf32>, tensor<32xf32>, tensor<4x16xf32>)
      attributes {hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %mm = linalg.matmul ins(%a, %b : tensor<16x32xf16>, tensor<32x64xf16>)
        outs(%acc : tensor<16x64xf32>) -> tensor<16x64xf32>
    %rv = tensor.empty() : tensor<32xf32>
    %ri = tensor.empty() : tensor<32xi32>
    %r:2 = hfusion.reduce_with_index {tie_break_left = false} <min>
        ins(%rsrc, %ridx : tensor<32x16xf32>, tensor<32x16xi32>)
        outs(%rv, %ri : tensor<32xf32>, tensor<32xi32>) dimensions = [1]
        -> tensor<32xf32>, tensor<32xi32>
    %mx_acc = tensor.empty() : tensor<4x16xf32>
    %mx = hfusion.matmul_mx
        ins(%ma, %mb, %sa, %sb :
            tensor<4x8xf8E5M2>, tensor<8x16xf8E5M2>,
            tensor<4x1xi8>, tensor<16x1xi8>)
        outs(%mx_acc : tensor<4x16xf32>) -> tensor<4x16xf32>
    return %mm, %r#0, %mx : tensor<16x64xf32>, tensor<32xf32>, tensor<4x16xf32>
  }
}

// -----

// Register-based target:
// - Standard linalg.reduce with arith.maxui lowers with unsigned_src = true.
// - Legacy hfusion.reduce_with_index propagates unsigned_src and already_initialize_init.
// - Legacy hfusion.matmul_mx lowers to hivm.hir.mmadmxL1.
// - Legacy hfusion.cast = #hfusion.type_fn<cast_signed> on linalg.elemwise_binary
//   is consumed by compat in the same partial conversion.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  // CHECK-LABEL: func.func @mixed_regbase_reduction_and_matmul_mx
  // CHECK: hivm.hir.vadd
  // CHECK: hivm.hir.vreduce {already_initialize_init} <max>
  // CHECK-SAME: unsigned_src = true
  // CHECK: hivm.hir.vreduce {already_initialize_init} <max_with_index_left>
  // CHECK-SAME: unsigned_src = true
  // CHECK: hivm.hir.mmadmxL1
  func.func @mixed_regbase_reduction_and_matmul_mx(
      %x: tensor<8xf32>, %y: tensor<8xf32>, %out: tensor<8xf32>,
      %usrc: tensor<8x16xi32>, %uinit: tensor<8xi32>,
      %ma: tensor<4x8xf8E5M2>, %mb: tensor<8x16xf8E5M2>,
      %sa: tensor<4x1xi8>, %sb: tensor<16x1xi8>)
      -> (tensor<8xf32>, tensor<8xi32>, tensor<8xi32>, tensor<4x16xf32>) {
    %add = linalg.elemwise_binary {fun = #linalg.binary_fn<add>, hfusion.cast = #hfusion.type_fn<cast_signed>}
        ins(%x, %y : tensor<8xf32>, tensor<8xf32>) outs(%out : tensor<8xf32>) -> tensor<8xf32>
    %neutral = arith.constant 0 : i32
    %zeros = linalg.fill ins(%neutral : i32) outs(%uinit : tensor<8xi32>) -> tensor<8xi32>
    %maxu = linalg.reduce ins(%usrc : tensor<8x16xi32>) outs(%zeros : tensor<8xi32>) dimensions = [1]
      (%in: i32, %acc: i32) {
        %m = arith.maxui %in, %acc : i32
        linalg.yield %m : i32
      } {already_initialize_init}
    %ri = tensor.empty() : tensor<8xi32>
    %rwi:2 = hfusion.reduce_with_index {already_initialize_init, tie_break_left = true, unsigned_src = true}
        <max> ins(%usrc : tensor<8x16xi32>)
        outs(%uinit, %ri : tensor<8xi32>, tensor<8xi32>) dimensions = [1]
        -> tensor<8xi32>, tensor<8xi32>
    %mx_acc = tensor.empty() : tensor<4x16xf32>
    %mx = hfusion.matmul_mx
        ins(%ma, %mb, %sa, %sb :
            tensor<4x8xf8E5M2>, tensor<8x16xf8E5M2>,
            tensor<4x1xi8>, tensor<16x1xi8>)
        outs(%mx_acc : tensor<4x16xf32>) -> tensor<4x16xf32>
    return %add, %maxu, %rwi#0, %mx : tensor<8xf32>, tensor<8xi32>, tensor<8xi32>, tensor<4x16xf32>
  }
}

// -----

// Legacy bitcast typed numeric attribute on standard Linalg op must fail
// explicitly rather than being silently dropped.
func.func @reject_legacy_bitcast_on_linalg(
    %a: tensor<8xi32>, %b: tensor<8xi32>, %out: tensor<8xi32>) -> tensor<8xi32> {
  // expected-error@+1 {{failed to legalize operation 'linalg.elemwise_binary' that was explicitly marked illegal}}
  %0 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>, hfusion.cast = #hfusion.type_fn<bitcast>}
      ins(%a, %b : tensor<8xi32>, tensor<8xi32>) outs(%out : tensor<8xi32>) -> tensor<8xi32>
  return %0 : tensor<8xi32>
}
