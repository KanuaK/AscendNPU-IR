// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend910B1 -hivm-plan-memory | FileCheck %s

!ub = memref<16xf32, #hivm.address_space<ub>>
!gm = memref<16xf32, #hivm.address_space<gm>>

// CHECK-LABEL: func.func @if_yields_live_buffers
// CHECK-DAG: %[[ZERO0:.*]] = arith.constant 0 : i64
// CHECK-DAG: %[[NEXT0:.*]] = arith.constant 64 : i64
// CHECK-DAG: hivm.hir.pointer_cast(%[[ZERO0]])
// CHECK-DAG: hivm.hir.pointer_cast(%[[NEXT0]])
func.func @if_yields_live_buffers(%take: i1, %x: !gm, %y: !gm, %out: !gm) {
  %a = memref.alloc() : !ub
  %b = memref.alloc() : !ub
  hivm.hir.load ins(%x : !gm) outs(%a : !ub)
  hivm.hir.load ins(%y : !gm) outs(%b : !ub)
  %selected = scf.if %take -> (!ub) {
    scf.yield %a : !ub
  } else {
    scf.yield %b : !ub
  }
  hivm.hir.store ins(%selected : !ub) outs(%out : !gm)
  hivm.hir.store ins(%a : !ub) outs(%x : !gm)
  hivm.hir.store ins(%b : !ub) outs(%y : !gm)
  return
}

// CHECK-LABEL: func.func @for_can_return_initial_buffer
// CHECK-DAG: %[[ZERO1:.*]] = arith.constant 0 : i64
// CHECK-DAG: %[[NEXT1:.*]] = arith.constant 64 : i64
// CHECK-DAG: hivm.hir.pointer_cast(%[[ZERO1]])
// CHECK-DAG: hivm.hir.pointer_cast(%[[NEXT1]])
func.func @for_can_return_initial_buffer(%n: index, %x: !gm, %y: !gm, %out: !gm) {
  %a = memref.alloc() : !ub
  %b = memref.alloc() : !ub
  hivm.hir.load ins(%x : !gm) outs(%a : !ub)
  hivm.hir.load ins(%y : !gm) outs(%b : !ub)
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %selected = scf.for %i = %c0 to %n step %c1 iter_args(%carry = %a) -> (!ub) {
    scf.yield %b : !ub
  }
  hivm.hir.store ins(%selected : !ub) outs(%out : !gm)
  hivm.hir.store ins(%a : !ub) outs(%x : !gm)
  hivm.hir.store ins(%b : !ub) outs(%y : !gm)
  return
}

// CHECK-LABEL: func.func @while_can_return_initial_buffer
// CHECK-DAG: %[[ZERO2:.*]] = arith.constant 0 : i64
// CHECK-DAG: %[[NEXT2:.*]] = arith.constant 64 : i64
// CHECK-DAG: hivm.hir.pointer_cast(%[[ZERO2]])
// CHECK-DAG: hivm.hir.pointer_cast(%[[NEXT2]])
func.func @while_can_return_initial_buffer(%take: i1, %x: !gm, %y: !gm, %out: !gm) {
  %a = memref.alloc() : !ub
  %b = memref.alloc() : !ub
  hivm.hir.load ins(%x : !gm) outs(%a : !ub)
  hivm.hir.load ins(%y : !gm) outs(%b : !ub)
  %false = arith.constant false
  %result:2 = scf.while (%run = %take, %carry = %a) : (i1, !ub) -> (i1, !ub) {
    scf.condition(%run) %run, %carry : i1, !ub
  } do {
  ^bb0(%run: i1, %carry: !ub):
    scf.yield %false, %b : i1, !ub
  }
  hivm.hir.store ins(%result#1 : !ub) outs(%out : !gm)
  hivm.hir.store ins(%a : !ub) outs(%x : !gm)
  hivm.hir.store ins(%b : !ub) outs(%y : !gm)
  return
}
