// RUN: split-file %s %t
// RUN: not bishengir-opt %t/input.mlir @%t/membase.rsp -mlir-disable-threading -mlir-print-ir-after-failure 2>&1 | FileCheck %s --implicit-check-not='Overwriting the target by the pass option'
// RUN: not bishengir-opt %t/input.mlir @%t/regbase.rsp -mlir-disable-threading -mlir-print-ir-after-failure 2>&1 | FileCheck %s --implicit-check-not='Overwriting the target by the pass option' --check-prefix=REG

// The pass entries used from Python return the nested pipeline failure to
// bishengir-opt. The caller's module still owns its original function.
// CHECK-COUNT-1: warning: Overwriting the target by the pass option
// CHECK-DAG: invalid core counts for target 'Ascend910B1'
// CHECK-DAG: Failed to run BiShengHIR pipeline
// CHECK: IR Dump After {{.*}}Failed (bishengir-compile)
// CHECK: func.func @original
// REG-COUNT-1: warning: Overwriting the target by the pass option
// REG: invalid core counts for target 'Ascend950PR_9579'
// REG: IR Dump After {{.*}}Failed (bishengir-compile-regbase)
// REG: func.func @original

//--- membase.rsp
"--pass-pipeline=builtin.module(bishengir-compile{target=Ascend910B1 custom-aic-number=-5 custom-aiv-number=10})"
//--- regbase.rsp
"--pass-pipeline=builtin.module(bishengir-compile-regbase{target=Ascend950PR_9579 use-pipeline-version=1 custom-aic-number=-5 custom-aiv-number=10})"
//--- input.mlir
module attributes {hacc.target = #hacc.target<"Ascend910B3">} {
  func.func @original() {
    return
  }
}
