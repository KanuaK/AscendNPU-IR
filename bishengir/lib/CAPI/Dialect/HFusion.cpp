//===-- HFusion.cpp - C Interface for HFusion dialect -------------*- C -*-===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//

#include "bishengir-c/Dialect/HFusion.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HFusion/Transforms/NumericCastCompat.h"
#include "mlir/CAPI/Registration.h"

namespace {
void insertHFusion(MlirDialectRegistry registry) {
  auto *native = unwrap(registry);
  native->insert<mlir::hfusion::HFusionDialect>();
  mlir::hfusion::registerNumericCastCompatExtension(*native);
}
MlirDialect loadHFusion(MlirContext ctx) {
  mlir::DialectRegistry registry;
  mlir::hfusion::registerNumericCastCompatExtension(registry);
  unwrap(ctx)->appendDialectRegistry(registry);
  return wrap(unwrap(ctx)->getOrLoadDialect<mlir::hfusion::HFusionDialect>());
}
MlirStringRef hfusionNamespace() {
  return wrap(mlir::hfusion::HFusionDialect::getDialectNamespace());
}
} // namespace

MlirDialectHandle mlirGetDialectHandle__hfusion__() {
  static MlirDialectRegistrationHooks hooks{insertHFusion, loadHFusion,
                                            hfusionNamespace};
  return MlirDialectHandle{&hooks};
}
