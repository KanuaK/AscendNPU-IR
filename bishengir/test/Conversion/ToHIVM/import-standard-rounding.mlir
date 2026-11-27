// RUN: bishengir-opt %s --import-standard-triton-kernel --convert-standard-to-hivm | FileCheck %s --implicit-check-not=#hfusion

// A narrowed tl.dot result from existing Triton adapters carries this attribute.
// The scalar operation executed inside the device loop must retain RTNE.
// CHECK-LABEL: func.func @narrow(
// CHECK: arith.truncf {{.*}} to_nearest_even : f32 to f16
func.func @narrow(%acc: tensor<8xf32>) -> tensor<8xf16> attributes {global_kernel} {
  %n = arith.truncf %acc {round_mode = #hfusion.round_mode<rint>} : tensor<8xf32> to tensor<8xf16>
  return %n : tensor<8xf16>
}
