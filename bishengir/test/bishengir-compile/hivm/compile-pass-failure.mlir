// RUN: not bishengir-opt %s -mlir-disable-threading -mlir-print-ir-after-failure \
// RUN:   -pass-pipeline='builtin.module(bishengir-compile{target=Ascend910B1 custom-aic-number=-5 custom-aiv-number=10})' 2>&1 | FileCheck %s

// RUN: not bishengir-opt %s -mlir-disable-threading -mlir-print-ir-after-failure \
// RUN:   -pass-pipeline='builtin.module(bishengir-compile-regbase{target=Ascend950PR_9579 use-pipeline-version=1 custom-aic-number=-5 custom-aiv-number=10})' 2>&1 | FileCheck %s --check-prefix=REG

// The pass entries used from Python return the nested pipeline failure to
// bishengir-opt. The caller's module still owns its original function.
// CHECK-DAG: invalid core counts for target 'Ascend910B1'
// CHECK-DAG: Failed to run BiShengHIR pipeline
// CHECK: IR Dump After {{.*}}Failed (bishengir-compile)
// CHECK: func.func @original
// REG: invalid core counts for target 'Ascend950PR_9579'
// REG: IR Dump After {{.*}}Failed (bishengir-compile-regbase)
// REG: func.func @original

module {
  func.func @original() {
    return
  }
}
