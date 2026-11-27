// RUN: bishengir-opt %s --import-standard-triton-kernel --split-input-file --verify-diagnostics

// The dialect inside a dictionary is observable even when the key is generic.
// expected-error @+1 {{expected a pre-tiled Triton kernel}}
module {
  func.func @nested() attributes {global_kernel, adapter = {rounding = #hfusion.round_mode<floor>}} {
    return
  }
}

// -----

// The standard route cannot discard either of two conflicting rounding modes.
// expected-error @+1 {{expected a pre-tiled Triton kernel}}
module {
  func.func @conflict(%acc: tensor<8xf32>) -> tensor<8xf16> attributes {global_kernel} {
    %n = arith.truncf %acc toward_zero {round_mode = #hfusion.round_mode<rint>} : tensor<8xf32> to tensor<8xf16>
    return %n : tensor<8xf16>
  }
}
