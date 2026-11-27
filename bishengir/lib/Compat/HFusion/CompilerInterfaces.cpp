//===- CompilerInterfaces.cpp - Legacy HFusion dialect interfaces
//------------===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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

#include "bishengir/Compat/HFusion/CompilerInterfaces.h"
#include "bishengir/Compat/HFusion/DeviceMapping.h"
#include "bishengir/Config/bishengir-config.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HIVM/Utils/NumericCastUtils.h"
#include "mlir/IR/DialectRegistry.h"

using namespace mlir;

namespace {

class HFusionDeviceMapping final
    : public bishengir::DeviceMappingDialectInterface {
public:
  using DeviceMappingDialectInterface::DeviceMappingDialectInterface;
  bishengir::AddInputPatterns getPatterns() const override {
    return bishengir::compat::populateHFusionToHIVM;
  }
};

class HFusionNumericCastAttrInterface final
    : public hivm::NumericCastAttrInterface {
public:
  using NumericCastAttrInterface::NumericCastAttrInterface;

  std::optional<hivm::RoundMode>
  decodeRoundMode(Attribute attr) const override {
    auto roundAttr = dyn_cast<hfusion::RoundModeAttr>(attr);
    if (!roundAttr)
      return std::nullopt;
    switch (roundAttr.getValue()) {
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
    case hfusion::RoundMode::HYBRID:
      return hivm::RoundMode::HYBRID;
#endif
    case hfusion::RoundMode::RINT:
      return hivm::RoundMode::RINT;
    case hfusion::RoundMode::ROUND:
      return hivm::RoundMode::ROUND;
    case hfusion::RoundMode::CEIL:
      return hivm::RoundMode::CEIL;
    case hfusion::RoundMode::FLOOR:
      return hivm::RoundMode::FLOOR;
    case hfusion::RoundMode::TRUNC:
      return hivm::RoundMode::TRUNC;
    case hfusion::RoundMode::ODD:
      return hivm::RoundMode::ODD;
    case hfusion::RoundMode::TRUNCWITHOVERFLOW:
      return hivm::RoundMode::TRUNCWITHOVERFLOW;
    }
    return std::nullopt;
  }

  std::optional<hivm::UnsignedMode>
  decodeUnsignedMode(Attribute attr) const override {
    auto unsignedAttr = dyn_cast<hfusion::UnsignedModeAttr>(attr);
    if (!unsignedAttr)
      return std::nullopt;
    switch (unsignedAttr.getValue()) {
    case hfusion::UnsignedMode::SI2SI:
      return hivm::UnsignedMode::SI2SI;
    case hfusion::UnsignedMode::SI2UI:
      return hivm::UnsignedMode::SI2UI;
    case hfusion::UnsignedMode::UI2SI:
      return hivm::UnsignedMode::UI2SI;
    case hfusion::UnsignedMode::UI2UI:
      return hivm::UnsignedMode::UI2UI;
    }
    return std::nullopt;
  }
};

} // namespace

void bishengir::compat::registerHFusionCompilerInterfaces(
    DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *, hfusion::HFusionDialect *dialect) {
    dialect->addInterfaces<HFusionNumericCastAttrInterface,
                           HFusionDeviceMapping>();
  });
}
