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

// Each iteration reads the previous value after writing the replacement.
// With take and save true and two iterations, out must contain x.
// CHECK-LABEL: func.func @late_read_through_select
// CHECK-DAG: %[[ZERO3:.*]] = arith.constant 0 : i64
// CHECK-DAG: %[[NEXT3:.*]] = arith.constant 64 : i64
// CHECK: %[[SEED:.*]] = hivm.hir.pointer_cast(%[[ZERO3]])
// CHECK: %[[FREE:.*]] = hivm.hir.pointer_cast(%[[NEXT3]])
// CHECK: %[[RESULT:[a-zA-Z0-9_]+]]:2 = scf.for {{.*}} iter_args(%[[PREV:[a-zA-Z0-9_]+]] = %[[SEED]], %[[SPARE:[a-zA-Z0-9_]+]] = %[[FREE]])
// CHECK: %[[SELECT:[a-zA-Z0-9_]+]] = arith.select {{.*}}, %[[PREV]], %{{.*}}
// CHECK: hivm.hir.load ins({{.*}}) outs(%[[SPARE]] :
// CHECK: scf.if
// CHECK: hivm.hir.store ins(%[[SELECT]] :
// CHECK: scf.yield %[[SPARE]], %[[PREV]]
// CHECK: hivm.hir.store ins(%[[RESULT]]#0 :
func.func @late_read_through_select(%n: index, %take: i1, %save: i1, %initial: !gm,
    %x: !gm, %y: !gm, %out: !gm, %last: !gm, %fallback: !ub) {
  %seed = memref.alloc() : !ub
  hivm.hir.load ins(%initial : !gm) outs(%seed : !ub)
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %result = scf.for %i = %c0 to %n step %c1 iter_args(%carry = %seed) -> (!ub) {
    %first = arith.cmpi eq, %i, %c0 : index
    %source = arith.select %first, %x, %y : !gm
    %selection = arith.select %take, %carry, %fallback : !ub
    %next = memref.alloc() : !ub
    hivm.hir.load ins(%source : !gm) outs(%next : !ub)
    scf.if %save {
      hivm.hir.store ins(%selection : !ub) outs(%out : !gm)
    }
    scf.yield %next : !ub
  }
  hivm.hir.store ins(%result : !ub) outs(%last : !gm)
  return
}

// The scalar memref accesses follow the same cross-iteration rules as HIVM.
// On two iterations this stores 0 from the first iteration in out.
!word = memref<1xi32, #hivm.address_space<ub>>
!outword = memref<1xi32, #hivm.address_space<gm>>
// CHECK-LABEL: func.func @late_scalar_read
// CHECK: scf.for {{.*}} iter_args(%[[OLD:[a-zA-Z0-9_]+]] = %{{[^,]*}}, %[[NEW:[a-zA-Z0-9_]+]] = %{{[^)]*}})
// CHECK: memref.store %{{.*}}, %[[NEW]][
// CHECK: memref.load %[[OLD]][
// CHECK: scf.yield %[[NEW]], %[[OLD]]
func.func @late_scalar_read(%initial: i32, %out: !outword) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %seed = memref.alloc() : !word
  memref.store %initial, %seed[%c0] : !word
  %result = scf.for %i = %c0 to %c2 step %c1 iter_args(%prev = %seed) -> (!word) {
    %next = memref.alloc() : !word
    %step = arith.index_cast %i : index to i32
    memref.store %step, %next[%c0] : !word
    %old = memref.load %prev[%c0] : !word
    memref.store %old, %out[%c0] : !outword
    scf.yield %next : !word
  }
  return
}
