// RUN: bishengir-opt %s --hivm-vectorize --verify-each -split-input-file \
// RUN:   | FileCheck %s --implicit-check-not=hfusion

// Verify native HIVM vectorization lowers vcast across rounding, tie,
// negative, overflow/wrap, saturation, and signed/unsigned boundaries using
// native MLIR/HIVM representations with zero HFusion ops or attributes.

module {
  func.func @float_round_modes(%src: tensor<64xf32>, %init: tensor<64xf32>)
      -> (tensor<64xf32>, tensor<64xf32>, tensor<64xf32>, tensor<64xf32>,
          tensor<64xf32>) {
    %rint = hivm.hir.vcast ins(%src : tensor<64xf32>) outs(%init : tensor<64xf32>)
        round_mode = <rint> -> tensor<64xf32>
    %round = hivm.hir.vcast ins(%src : tensor<64xf32>) outs(%init : tensor<64xf32>)
        round_mode = <round> -> tensor<64xf32>
    %floor = hivm.hir.vcast ins(%src : tensor<64xf32>) outs(%init : tensor<64xf32>)
        round_mode = <floor> -> tensor<64xf32>
    %ceil = hivm.hir.vcast ins(%src : tensor<64xf32>) outs(%init : tensor<64xf32>)
        round_mode = <ceil> -> tensor<64xf32>
    %trunc = hivm.hir.vcast ins(%src : tensor<64xf32>) outs(%init : tensor<64xf32>)
        round_mode = <trunc> -> tensor<64xf32>
    return %rint, %round, %floor, %ceil, %trunc
        : tensor<64xf32>, tensor<64xf32>, tensor<64xf32>, tensor<64xf32>,
          tensor<64xf32>
  }
}

// CHECK-LABEL: func.func private @float_round_modes_fused_0
// CHECK-DAG: math.roundeven {{.*}} : vector<64xf32>
// CHECK-DAG: math.round {{.*}} : vector<64xf32>
// CHECK-DAG: math.floor {{.*}} : vector<64xf32>
// CHECK-DAG: math.ceil {{.*}} : vector<64xf32>
// CHECK-DAG: math.trunc {{.*}} : vector<64xf32>
// CHECK-NOT: hivm.hir.vcast

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_950z">} {
  func.func @int_narrow_wrap_and_sat(%src: tensor<64xi32>, %init: tensor<64xi8>)
      -> (tensor<64xi8>, tensor<64xi8>, tensor<64xi8>, tensor<64xi8>) {
    %wrap_si = hivm.hir.vcast {enable_saturate = false,
                               hivm.unsigned_mode = #hivm.unsigned_mode<si2si>}
        ins(%src : tensor<64xi32>) outs(%init : tensor<64xi8>)
        round_mode = <truncwithoverflow> -> tensor<64xi8>
    %wrap_ui = hivm.hir.vcast {enable_saturate = false}
        ins(%src : tensor<64xi32>) outs(%init : tensor<64xi8>)
        round_mode = <trunc> cast = <cast_unsigned> -> tensor<64xi8>
    %sat_si2si = hivm.hir.vcast {enable_saturate = true}
        ins(%src : tensor<64xi32>) outs(%init : tensor<64xi8>)
        round_mode = <trunc> -> tensor<64xi8>
    %sat_si2ui = hivm.hir.vcast {enable_saturate = true,
                                 hivm.unsigned_mode = #hivm.unsigned_mode<si2ui>}
        ins(%src : tensor<64xi32>) outs(%init : tensor<64xi8>)
        round_mode = <trunc> -> tensor<64xi8>
    return %wrap_si, %wrap_ui, %sat_si2si, %sat_si2ui
        : tensor<64xi8>, tensor<64xi8>, tensor<64xi8>, tensor<64xi8>
  }
}

// CHECK-LABEL: func.func private @int_narrow_wrap_and_sat_fused_0
// CHECK-DAG: arith.maxsi
// CHECK-DAG: arith.minsi
// CHECK-DAG: arith.trunci {{.*}} : vector<64xi32> to vector<64xi8>
// CHECK-NOT: hivm.hir.vcast

// -----

module {
  func.func @float_to_int_and_bool(%f: tensor<64xf32>, %b: tensor<64xi1>,
                                   %iinit: tensor<64xi32>, %finit: tensor<64xf32>)
      -> (tensor<64xi32>, tensor<64xf32>) {
    %si = hivm.hir.vcast {enable_saturate = true}
        ins(%f : tensor<64xf32>) outs(%iinit : tensor<64xi32>)
        round_mode = <trunc> cast = <cast_signed> -> tensor<64xi32>
    %bf = hivm.hir.vcast ins(%b : tensor<64xi1>) outs(%finit : tensor<64xf32>)
        round_mode = <rint> -> tensor<64xf32>
    return %si, %bf : tensor<64xi32>, tensor<64xf32>
  }
}

// CHECK-LABEL: func.func private @float_to_int_and_bool_fused_0
// CHECK-DAG: hivm.hir.device_cast {{.*}}enable_saturate = true{{.*}}round_mode = #hivm.round_mode<trunc>{{.*}} : vector<64xf32> to vector<64xi32>
// CHECK-DAG: arith.select {{.*}} : vector<64xi1>, vector<64xf32>
// CHECK-NOT: hivm.hir.vcast
