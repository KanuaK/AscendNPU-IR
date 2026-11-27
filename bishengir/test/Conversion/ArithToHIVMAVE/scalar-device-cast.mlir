// RUN: bishengir-opt %s -convert-arith-to-hivmave | FileCheck %s --check-prefix=AVE
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_9589 -convert-arith-to-hivmave -convert-hivmave-to-ave-intrin | FileCheck %s --check-prefix=INTRIN

// AVE-LABEL: func.func @scalar_sat
// AVE: llvm.insertelement
// AVE: ave.hir.pge {{.*}}vector<64xi1>
// AVE: ave.hir.vfptosi {{.*}}<round>{{.*}}sat = true
// AVE: llvm.extractelement
// INTRIN-LABEL: func.func @scalar_sat
// INTRIN: llvm.insertelement
// INTRIN: pge.b32
// INTRIN: vcvtfi.f322s32.x
// INTRIN: llvm.extractelement
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @scalar_sat(%a: f32) -> i32 attributes {hivm.vector_function} {
    %r = hivm.hir.device_cast %a {cast = #hivm.cast<cast_signed>, enable_saturate = true, round_mode = #hivm.round_mode<round>} : f32 to i32
    return %r : i32
  }
}
