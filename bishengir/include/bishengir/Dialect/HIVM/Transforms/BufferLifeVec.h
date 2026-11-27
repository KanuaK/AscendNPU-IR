//===- BufferLifeVec.h - Lives grouped by interval ---------*- C++ -*-===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may obtain a copy of the License at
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

#ifndef BISHENG_DIALECT_HIVM_TRANSFORMS_BUFFER_LIFE_VEC_H
#define BISHENG_DIALECT_HIVM_TRANSFORMS_BUFFER_LIFE_VEC_H

#include "bishengir/Transforms/Memory/BufferLifetimes.h"

namespace mlir::hivm {
using BufferLifeVec = ::bishengir::memory::BufferLifetimes;
using BufferLifeView = ::bishengir::memory::BufferLifetime;
} // namespace mlir::hivm

#endif // BISHENG_DIALECT_HIVM_TRANSFORMS_BUFFER_LIFE_VEC_H
