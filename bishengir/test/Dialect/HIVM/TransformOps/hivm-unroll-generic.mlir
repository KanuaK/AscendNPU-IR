// RUN: bishengir-opt %s --hivm-generic-unroller="only-scalarize-tagged=true" -split-input-file | FileCheck %s --check-prefix=TAGGED
// RUN: bishengir-opt %s --hivm-generic-unroller -split-input-file | FileCheck %s --check-prefix=ALL

// Tagged-only mode scalarizes marked reductions (including f16->f32
// accumulation promotion) while leaving unmarked vectorizable reductions intact.

// TAGGED-LABEL: func.func @tagged_vs_untagged_f16
// TAGGED: arith.extf {{.*}} : f16 to f32
// TAGGED: arith.mulf {{.*}} : f32
// TAGGED: arith.truncf {{.*}} : f32 to f16
// TAGGED: linalg.reduce
// TAGGED-SAME: ins(%arg0 : tensor<8xf16>)
// ALL-LABEL: func.func @tagged_vs_untagged_f16
// ALL: arith.extf {{.*}} : f16 to f32
// ALL: arith.mulf {{.*}} : f32
// ALL: arith.truncf {{.*}} : f32 to f16
// ALL: linalg.reduce
func.func @tagged_vs_untagged_f16(%arg0: tensor<8xf16>, %pinit: tensor<f16>,
                                  %sinit: tensor<f16>) -> (tensor<f16>, tensor<f16>) {
  %prod = linalg.reduce ins(%arg0 : tensor<8xf16>) outs(%pinit : tensor<f16>)
      dimensions = [0] {hivm.vectorize.scalarize}
      (%in: f16, %acc: f16) {
        %m = arith.mulf %in, %acc : f16
        linalg.yield %m : f16
      }
  %sum = linalg.reduce
      ins(%arg0 : tensor<8xf16>) outs(%sinit : tensor<f16>) dimensions = [0]
      (%in: f16, %acc: f16) {
        %a = arith.addf %in, %acc : f16
        linalg.yield %a : f16
      }
  return %prod, %sum : tensor<f16>, tensor<f16>
}

// -----

// Untagged non-vectorizable reduction (i64 andi) is skipped in tagged-only
// mode and scalarized in full mode.

// TAGGED-LABEL: func.func @untagged_non_vectorizable_i64
// TAGGED: linalg.reduce
// ALL-LABEL: func.func @untagged_non_vectorizable_i64
// ALL-NOT: linalg.reduce
// ALL: scf.for
// ALL: arith.andi {{.*}} : i64
func.func @untagged_non_vectorizable_i64(%arg0: tensor<2x4xi64>,
                                         %init: tensor<4xi64>) -> tensor<4xi64> {
  %red = linalg.reduce ins(%arg0 : tensor<2x4xi64>) outs(%init : tensor<4xi64>)
      dimensions = [0]
      (%in: i64, %acc: i64) {
        %v = arith.andi %in, %acc : i64
        linalg.yield %v : i64
      }
  return %red : tensor<4xi64>
}
