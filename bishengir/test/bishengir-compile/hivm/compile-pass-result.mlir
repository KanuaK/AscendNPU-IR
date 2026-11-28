// REQUIRES: hivmc
// UNSUPPORTED: bishengir_published
// RUN: split-file %s %t
// RUN: cd %t && bishengir-opt %S/../triton/compile-triton-add.mlir @membase.rsp | FileCheck %s
// RUN: cd %t && bishengir-opt %S/../triton/compile-triton-add.mlir @regbase.rsp | FileCheck %s

// RUN: not bishengir-compile %S/../triton/compile-triton-add.mlir --target=Ascend950PR_9579 --use-pipeline-version=2 --enable-vf-stack-limit=true 2>&1 | FileCheck %s --check-prefix=STACK
// STACK: VF stack limiting and non-default VF fusion modes require RegBase pipeline version 1

// Both embedded drivers must return the compiled kernel to the normal opt
// printer. Each response file keeps pass names separate from lit tool names.
// CHECK: llvm.func {{[^@]*}}@test_basic__kernel0

//--- membase.rsp
"--pass-pipeline=builtin.module(bishengir-compile{target=Ascend910B1 enable-triton-kernel-compile=true enable-hfusion-compile=true enable-lir-compile=false o=membase.o})"
//--- regbase.rsp
"--pass-pipeline=builtin.module(bishengir-compile-regbase{target=Ascend950PR_9579 use-pipeline-version=2 enable-triton-kernel-compile=true enable-hfusion-compile=true enable-lir-compile=false o=regbase.o})"
