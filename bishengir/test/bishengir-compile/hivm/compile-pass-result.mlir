// REQUIRES: hivmc, enable-lir-compile
// RUN: split-file %s %t
// RUN: cd %t && bishengir-opt %S/../triton/compile-triton-add.mlir @membase.rsp | FileCheck %s --check-prefix=MEMBASE
// RUN: cd %t && bishengir-opt copy.mlir @regbase.rsp | FileCheck %s --check-prefix=REGBASE

// RUN: test -s %t/membase.o && test -s %t/regbase.o
// RUN: not bishengir-compile %S/../triton/compile-triton-add.mlir --target=Ascend950PR_9579 --use-pipeline-version=2 --enable-vf-stack-limit=true 2>&1 | FileCheck %s --check-prefix=STACK
// STACK: VF stack limiting and non-default VF fusion modes require RegBase pipeline version 1

// Compile two public entry representations and return their final IR to opt.
// The selected HIVM copy can target C310 with both CANN 9.0 and 9.1 tools.
// MEMBASE: llvm.func {{[^@]*}}@test_basic__kernel0
// REGBASE: llvm.func {{[^@]*}}@copy_tile

//--- membase.rsp
"--pass-pipeline=builtin.module(bishengir-compile{target=Ascend910B1 enable-triton-kernel-compile=true enable-hfusion-compile=true o=membase.o})"
//--- regbase.rsp
"--pass-pipeline=builtin.module(bishengir-compile-regbase{target=Ascend950PR_9579 enable-hfusion-compile=false enable-hivm-compile=true disable-ffts=true enable-static-bare-ptr=true enable-lib-call-no-inline=false o=regbase.o})"

//--- copy.mlir
!gm = memref<16xf32, #hivm.address_space<gm>>
!ub = memref<16xf32, #hivm.address_space<ub>>
func.func @copy_tile(%in: !gm, %out: !gm)
    attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>,
                hivm.func_core_type = #hivm.func_core_type<AIV>} {
  %tile = memref.alloc() : !ub
  hivm.hir.load ins(%in : !gm) outs(%tile : !ub)
  hivm.hir.store ins(%tile : !ub) outs(%out : !gm)
  return
}
