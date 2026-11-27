// RUN: bishengir-opt %s -convert-arith-to-hivmave -split-input-file | FileCheck %s

// Native #hivm.round_mode and #hivm.unsigned_mode attributes lower directly to
// AVE instructions with full rounding, signedness, overflow/wrap, and
// saturation semantics.

// CHECK-LABEL: @native_round_and_fp_cast
// CHECK: ave.hir.vtrc {{.*}}, <rint>, {{.*}} : vector<64xf32>, vector<64xi1>, vector<64xf32>
// CHECK: ave.hir.vtrc {{.*}}, <round>, {{.*}} : vector<64xf32>, vector<64xi1>, vector<64xf32>
// CHECK: ave.hir.vtrc {{.*}}, <floor>, {{.*}} : vector<64xf32>, vector<64xi1>, vector<64xf32>
// CHECK: ave.hir.vtrc {{.*}}, <ceil>, {{.*}} : vector<64xf32>, vector<64xi1>, vector<64xf32>
// CHECK: ave.hir.vtrc {{.*}}, <trunc>, {{.*}} : vector<64xf32>, vector<64xi1>, vector<64xf32>
// CHECK: ave.hir.vtruncf {{.*}}, <rint>, true, <part_even>, {{.*}} : vector<64xf32>, vector<64xf16>, vector<64xi1>
// CHECK: ave.hir.vfptosi {{.*}}, <trunc>, {{.*}} {sat = true} : vector<64xf32>, vector<64xi1>, vector<64xi32>
func.func @native_round_and_fp_cast(%arg0: vector<64xf32>)
    -> (vector<64xf32>, vector<64xf32>, vector<64xf32>, vector<64xf32>,
        vector<64xf32>, vector<64xf16>, vector<64xi32>)
    attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %0 = math.round %arg0 {round_mode = #hivm.round_mode<rint>} : vector<64xf32>
  %1 = math.round %arg0 {round_mode = #hivm.round_mode<round>} : vector<64xf32>
  %2 = math.floor %arg0 : vector<64xf32>
  %3 = math.ceil %arg0 : vector<64xf32>
  %4 = math.trunc %arg0 : vector<64xf32>
  %5 = arith.truncf %arg0 {enable_saturate = true, round_mode = #hivm.round_mode<rint>} : vector<64xf32> to vector<64xf16>
  %6 = arith.fptosi %arg0 {round_mode = #hivm.round_mode<trunc>} : vector<64xf32> to vector<64xi32>
  return %0, %1, %2, %3, %4, %5, %6
      : vector<64xf32>, vector<64xf32>, vector<64xf32>, vector<64xf32>,
        vector<64xf32>, vector<64xf16>, vector<64xi32>
}

// -----

// Native #hivm.unsigned_mode on arith.trunci preserves wrap vs saturate across
// signed and unsigned boundaries.

// CHECK-LABEL: @native_trunci_i32_to_i8_modes
// CHECK: %[[C255:.*]] = arith.constant 255 : i32
// CHECK: %[[AND:.*]] = ave.hir.vand
// CHECK: ave.hir.vtrunci %[[AND]], false, {{.*}} {pp = #ave.vcvt_pp_type<pp0>, uni = #hivm.unsigned_mode<si2ui>}
// CHECK: %[[U8:.*]] = ave.hir.vtrunci %arg0, true, {{.*}} {pp = #ave.vcvt_pp_type<pp0>, uni = #hivm.unsigned_mode<ui2ui>}
// CHECK: %[[F16:.*]] = ave.hir.vuitofp %[[U8]], <part_even>, {{.*}}
// CHECK: ave.hir.vfptosi %[[F16]], <round>, {{.*}} {part = #ave.vcvt_part_type<part_even>, sat = true}
// CHECK: ave.hir.vtrunci %arg0, true, {{.*}} {pp = #ave.vcvt_pp_type<pp0>, uni = #hivm.unsigned_mode<si2ui>}
func.func @native_trunci_i32_to_i8_modes(%arg0: vector<64xi32>)
    -> (vector<64xi8>, vector<64xi8>, vector<64xi8>)
    attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %wrap = arith.trunci %arg0 {enable_saturate = false, round_mode = #hivm.round_mode<truncwithoverflow>, unsigned_mode = #hivm.unsigned_mode<si2si>} : vector<64xi32> to vector<64xi8>
  %ui2si_sat = arith.trunci %arg0 {enable_saturate = true, round_mode = #hivm.round_mode<round>, unsigned_mode = #hivm.unsigned_mode<ui2si>} : vector<64xi32> to vector<64xi8>
  %si2ui_sat = arith.trunci %arg0 {enable_saturate = true, round_mode = #hivm.round_mode<round>, unsigned_mode = #hivm.unsigned_mode<si2ui>} : vector<64xi32> to vector<64xi8>
  return %wrap, %ui2si_sat, %si2ui_sat : vector<64xi8>, vector<64xi8>, vector<64xi8>
}

// -----

// Legacy #hfusion.round_mode and #hfusion.unsigned_mode attributes continue to
// lower identically through the registered compatibility interface.

// CHECK-LABEL: @legacy_hfusion_attrs_compat
// CHECK: ave.hir.vtrc {{.*}}, <floor>, {{.*}} : vector<64xf32>, vector<64xi1>, vector<64xf32>
// CHECK: ave.hir.vtruncf {{.*}}, <ceil>, true, <part_even>, {{.*}} : vector<64xf32>, vector<64xf16>, vector<64xi1>
// CHECK: ave.hir.vtrunci {{.*}}, true, {{.*}} {pp = #ave.vcvt_pp_type<pp0>, uni = #hivm.unsigned_mode<si2ui>} : vector<64xi32>, vector<64xi8>, vector<64xi1>
func.func @legacy_hfusion_attrs_compat(%arg0: vector<64xf32>, %arg1: vector<64xi32>)
    -> (vector<64xf32>, vector<64xf16>, vector<64xi8>)
    attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %0 = math.round %arg0 {round_mode = #hfusion.round_mode<floor>} : vector<64xf32>
  %1 = arith.truncf %arg0 {enable_saturate = true, round_mode = #hfusion.round_mode<ceil>} : vector<64xf32> to vector<64xf16>
  %2 = arith.trunci %arg1 {enable_saturate = true, round_mode = #hfusion.round_mode<round>, unsigned_mode = #hfusion.unsigned_mode<si2ui>} : vector<64xi32> to vector<64xi8>
  return %0, %1, %2 : vector<64xf32>, vector<64xf16>, vector<64xi8>
}
