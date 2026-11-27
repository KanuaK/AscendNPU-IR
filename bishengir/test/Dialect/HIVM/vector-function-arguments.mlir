// RUN: bishengir-opt %s --hivm-simplify-vf-args | FileCheck %s --check-prefixes=COMMON,OPEN
// RUN: bishengir-opt %s --hivm-simplify-vf-args='closed-device-module=true' | FileCheck %s --check-prefixes=COMMON,CLOSED
// RUN: bishengir-opt %s --hfusion-simplify-vf-arg | FileCheck %s --check-prefixes=COMMON,CLOSED

// COMMON-LABEL: func.func private @inner(
// COMMON-SAME: %[[X:.*]]: i32 {test.first}, %[[Y:.*]]: i32 {test.last})
func.func private @inner(%x: i32 {test.first}, %unused: i64, %y: i32 {test.last}) -> i32 attributes {hivm.vector_function} {
  %sum = arith.addi %x, %y : i32
  return %sum : i32
}

// OPEN-LABEL: func.func @public_vf(
// OPEN-SAME: i32, {{.*}}: i64)
// CLOSED-LABEL: func.func @public_vf(
// CLOSED-SAME: i32)
func.func @public_vf(%x: i32, %unused: i64) -> i32 attributes {hivm.vector_function} {
  return %x : i32
}

// COMMON-LABEL: func.func private @escaping(
// COMMON-SAME: i32, {{.*}}: i64)
func.func private @escaping(%x: i32, %unused: i64) -> i32 attributes {hivm.vector_function} {
  return %x : i32
}

// COMMON-LABEL: func.func @entry(
// COMMON-SAME: i32, {{.*}}: i64)
func.func @entry(%x: i32, %u: i64) -> i32 attributes {hivm.vector_function, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
  return %x : i32
}

// COMMON-LABEL: func.func @caller(
// COMMON: call @inner({{[^,]*}}, {{[^,]*}}) : (i32, i32) -> i32
// COMMON: call @inner({{[^,]*}}, {{[^,]*}}) : (i32, i32) -> i32
// OPEN: call @public_vf({{.*}}) : (i32, i64) -> i32
// CLOSED: call @public_vf({{.*}}) : (i32) -> i32
func.func @caller(%x: i32, %unused: i64) -> (i32, (i32, i64) -> i32) {
  %a = func.call @inner(%x, %unused, %x) : (i32, i64, i32) -> i32
  %b = func.call @inner(%a, %unused, %x) : (i32, i64, i32) -> i32
  %c = func.call @public_vf(%b, %unused) : (i32, i64) -> i32
  %f = func.constant @escaping : (i32, i64) -> i32
  return %c, %f : i32, (i32, i64) -> i32
}
