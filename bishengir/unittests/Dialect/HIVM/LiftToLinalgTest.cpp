//===- LiftToLinalgTest.cpp - HIVM lift-to-linalg tests -------------------===//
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

#include "bishengir/Dialect/HIVM/TransformOps/LiftToLinalg.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/TransformOps/GenericUnroller.h"
#include "bishengir/Dialect/HIVM/TransformOps/VectorizeTransformOps.h"
#include "bishengir/Dialect/HIVM/Utils/NumericCastUtils.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include <limits>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Transform/IR/TransformOps.h"
#include "mlir/Dialect/Transform/Interfaces/TransformInterfaces.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"

#include "gtest/gtest.h"

#include <memory>
#include <string>

using namespace mlir;

namespace {

constexpr StringLiteral kUnaryPayload = R"mlir(
module {
  func.func @unary(%arg: tensor<8xf32>, %init: tensor<8xf32>) -> tensor<8xf32> {
    %0 = hivm.hir.vexp2 ins(%arg : tensor<8xf32>)
        outs(%init : tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
)mlir";

constexpr StringLiteral kBinaryPayload = R"mlir(
module {
  func.func @binary(%lhs: tensor<8xf32>, %rhs: tensor<8xf32>,
                    %init: tensor<8xf32>) -> tensor<8xf32> {
    %0 = hivm.hir.vadd ins(%lhs, %rhs : tensor<8xf32>, tensor<8xf32>)
        outs(%init : tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
)mlir";

constexpr StringLiteral kMulExtPayload = R"mlir(
module {
  func.func @mulext(%lhs: tensor<8xi32>, %rhs: tensor<8xi32>,
                    %low: tensor<8xi32>, %high: tensor<8xi32>) -> tensor<8xi32> {
    %0:2 = hivm.hir.vmulext
        ins(%lhs, %rhs : tensor<8xi32>, tensor<8xi32>)
        outs(%low, %high : tensor<8xi32>, tensor<8xi32>)
        -> tensor<8xi32>, tensor<8xi32>
    return %0#1 : tensor<8xi32>
  }
}
)mlir";

constexpr StringLiteral kIsInfPayload = R"mlir(
module {
  func.func @isinf(%arg: tensor<8xf32>, %init: tensor<8xi1>) -> tensor<8xi1> {
    %0 = hivm.hir.visinf ins(%arg : tensor<8xf32>)
        outs(%init : tensor<8xi1>) -> tensor<8xi1>
    return %0 : tensor<8xi1>
  }
}
)mlir";

constexpr StringLiteral kScalarOperandPayload = R"mlir(
module {
  func.func @scalar(%arg: tensor<8xf32>, %scalar: f32,
                    %init: tensor<8xf32>) -> tensor<8xf32> {
    %0 = hivm.hir.vadd ins(%arg, %scalar : tensor<8xf32>, f32)
        outs(%init : tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
)mlir";

constexpr StringLiteral kEmptyPayload = R"mlir(
module {
  func.func @empty(%arg: tensor<8xf32>) -> tensor<8xf32> {
    return %arg : tensor<8xf32>
  }
}
)mlir";

constexpr StringLiteral kGluePayload = R"mlir(
module {
  func.func @glue(%arg: tensor<8xf32>) -> tensor<8xi32> {
    %0 = hivm.hir.bitcast %arg : tensor<8xf32> -> tensor<8xi32>
    return %0 : tensor<8xi32>
  }
}
)mlir";

constexpr StringLiteral kMemRefPayload = R"mlir(
module {
  func.func @memref(%lhs: memref<8xf32>, %rhs: memref<8xf32>,
                    %init: memref<8xf32>) {
    hivm.hir.vadd ins(%lhs, %rhs : memref<8xf32>, memref<8xf32>)
        outs(%init : memref<8xf32>)
    return
  }
}
)mlir";

constexpr StringLiteral kBroadcastPayload = R"mlir(
module {
  func.func @broadcast(%lhs: tensor<8x1xf32>, %rhs: tensor<8x8xf32>,
                       %init: tensor<8x8xf32>) -> tensor<8x8xf32> {
    %0 = hivm.hir.vadd ins(%lhs, %rhs : tensor<8x1xf32>, tensor<8x8xf32>)
        outs(%init : tensor<8x8xf32>) broadcast = [1] -> tensor<8x8xf32>
    return %0 : tensor<8x8xf32>
  }
}
)mlir";

constexpr StringLiteral kBadBroadcastPayload = R"mlir(
module {
  func.func @bad_broadcast(%lhs: tensor<8x2xf32>, %rhs: tensor<8x8xf32>,
                           %init: tensor<8x8xf32>) -> tensor<8x8xf32> {
    %0 = hivm.hir.vadd ins(%lhs, %rhs : tensor<8x2xf32>, tensor<8x8xf32>)
        outs(%init : tensor<8x8xf32>) broadcast = [1] -> tensor<8x8xf32>
    return %0 : tensor<8x8xf32>
  }
}
)mlir";

constexpr StringLiteral kTransposePayload = R"mlir(
module {
  func.func @transpose(%lhs: tensor<4x8xf32>, %rhs: tensor<4x8xf32>,
                       %init: tensor<8x4xf32>) -> tensor<8x4xf32> {
    %0 = hivm.hir.vadd ins(%lhs, %rhs : tensor<4x8xf32>, tensor<4x8xf32>)
        outs(%init : tensor<8x4xf32>) transpose = [1, 0] -> tensor<8x4xf32>
    return %0 : tensor<8x4xf32>
  }
}
)mlir";

constexpr StringLiteral kBadTransposePayload = R"mlir(
module {
  func.func @bad_transpose(%lhs: tensor<8x8xf32>, %rhs: tensor<8x8xf32>,
                           %init: tensor<8x4xf32>) -> tensor<8x4xf32> {
    %0 = hivm.hir.vadd ins(%lhs, %rhs : tensor<8x8xf32>, tensor<8x8xf32>)
        outs(%init : tensor<8x4xf32>) transpose = [1, 0] -> tensor<8x4xf32>
    return %0 : tensor<8x4xf32>
  }
}
)mlir";

constexpr StringLiteral kTempBufferPayload = R"mlir(
module {
  func.func @temp(%lhs: tensor<8xf32>, %rhs: tensor<8xf32>,
                  %init: tensor<8xf32>, %temp: memref<8xf32>) -> tensor<8xf32> {
    %0 = hivm.hir.vadd ins(%lhs, %rhs : tensor<8xf32>, tensor<8xf32>)
        outs(%init : tensor<8xf32>) temp_buffer(%temp : memref<8xf32>)
        -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
)mlir";

constexpr StringLiteral kConcatPayload = R"mlir(
module {
  func.func @concat(%lhs: tensor<4x2xf32>, %rhs: tensor<4x2xf32>,
                    %init: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %0 = hivm.hir.vconcat dim(1) ins(%lhs, %rhs : tensor<4x2xf32>, tensor<4x2xf32>)
        outs(%init : tensor<4x4xf32>) -> tensor<4x4xf32>
    return %0 : tensor<4x4xf32>
  }
}
)mlir";

constexpr StringLiteral kCallPayload = R"mlir(
module {
  func.func private @vf(%lhs: tensor<8xf32>, %rhs: tensor<8xf32>,
                        %init: tensor<8xf32>) -> tensor<8xf32> attributes {hivm.vector_function, no_inline} {
    %0 = hivm.hir.vadd ins(%lhs, %rhs : tensor<8xf32>, tensor<8xf32>)
        outs(%init : tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }

  func.func @caller(%lhs: tensor<8xf32>, %rhs: tensor<8xf32>,
                    %init: tensor<8xf32>) -> tensor<8xf32> {
    %0 = call @vf(%lhs, %rhs, %init) : (tensor<8xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
)mlir";

constexpr StringLiteral kLiftLibrary = R"mlir(
module attributes {transform.with_named_sequence} {
  transform.named_sequence @entry(
      %root: !transform.any_op
  ) -> !transform.any_op {
    %lifted = transform.hivm.lift_to_linalg %root
        : (!transform.any_op) -> !transform.any_op
    transform.yield %lifted : !transform.any_op
  }
}
)mlir";

class LiftToLinalgTest : public ::testing::Test {
protected:
  void SetUp() override {
    registry
        .insert<arith::ArithDialect, func::FuncDialect, linalg::LinalgDialect,
                math::MathDialect, scf::SCFDialect, tensor::TensorDialect,
                transform::TransformDialect, hivm::HIVMDialect>();
    hivm::registerVectorizeTransformDialectExtension(registry);
    context = std::make_unique<MLIRContext>(registry);
    context->loadDialect<hivm::HIVMDialect>();
    context->loadDialect<arith::ArithDialect>();
    context->loadDialect<func::FuncDialect>();
    context->loadDialect<linalg::LinalgDialect>();
    context->loadDialect<math::MathDialect>();
    context->loadDialect<scf::SCFDialect>();
  }

  OwningOpRef<ModuleOp> parse(StringRef source) {
    return parseSourceString<ModuleOp>(source, context.get());
  }

  LogicalResult runEngine(ModuleOp module, std::string &error) {
    SmallVector<func::FuncOp> functions;
    module.walk([&](func::FuncOp function) { functions.push_back(function); });
    return hivm::liftFunctionsToLinalg(functions, error);
  }

  FailureOr<SmallVector<func::FuncOp>> runEngine(ModuleOp module) {
    std::string error;
    if (failed(runEngine(module, error)))
      return failure();
    SmallVector<func::FuncOp> functions;
    module.walk([&](func::FuncOp function) { functions.push_back(function); });
    return functions;
  }

  func::FuncOp lookupFunction(ModuleOp module, StringRef name) {
    auto function = module.lookupSymbol<func::FuncOp>(name);
    EXPECT_TRUE(function.getOperation());
    return function;
  }

  linalg::GenericOp getOnlyGeneric(func::FuncOp function) {
    linalg::GenericOp generic;
    function.walk([&](linalg::GenericOp candidate) {
      EXPECT_FALSE(generic.getOperation());
      generic = candidate;
    });
    return generic;
  }

  FailureOr<SmallVector<Operation *>> runLiftOp(ModuleOp payload,
                                                Operation *handleTarget,
                                                StringRef librarySource) {
    auto library = parse(librarySource);
    if (!library)
      return failure();
    auto entry = library->lookupSymbol<transform::NamedSequenceOp>("entry");
    if (!entry)
      return failure();

    transform::TransformState state =
        transform::detail::makeTransformStateForTesting(&entry.getBody(),
                                                        payload.getOperation());
    Block &body = entry.getBody().front();
    if (failed(mapEntryRoot(body, handleTarget, state)))
      return failure();
    if (failed(applyBody(body, state)))
      return failure();

    auto liftOp = findOp<transform::HIVMLiftToLinalgOp>(body);
    if (!liftOp)
      return failure();
    auto functions = state.getPayloadOps(liftOp.getResult());
    return SmallVector<Operation *>(functions.begin(), functions.end());
  }

  template <typename OpT> static OpT findOp(Block &body) {
    for (Operation &op : body.without_terminator())
      if (auto candidate = dyn_cast<OpT>(op))
        return candidate;
    return OpT();
  }

  static LogicalResult mapEntryRoot(Block &body, Operation *target,
                                    transform::TransformState &state) {
    SmallVector<SmallVector<transform::MappedValue>> mappings;
    mappings.push_back(SmallVector<transform::MappedValue>{target});
    return state.mapBlockArguments(body.getArguments(), mappings);
  }

  static LogicalResult applyBody(Block &body,
                                 transform::TransformState &state) {
    for (Operation &op : body.without_terminator()) {
      auto transformOp = dyn_cast<transform::TransformOpInterface>(&op);
      if (!transformOp)
        return failure();
      DiagnosedSilenceableFailure outcome = state.applyTransform(transformOp);
      if (!outcome.succeeded()) {
        (void)outcome.checkAndReport();
        return failure();
      }
    }
    return success();
  }

  DialectRegistry registry;
  std::unique_ptr<MLIRContext> context;
};

TEST_F(LiftToLinalgTest, LiftsUnaryMathOp) {
  auto payload = parse(kUnaryPayload);
  ASSERT_TRUE(payload.get());

  ASSERT_TRUE(succeeded(runEngine(*payload)));
  linalg::GenericOp generic = getOnlyGeneric(lookupFunction(*payload, "unary"));
  ASSERT_TRUE(generic);
  EXPECT_EQ(generic.getNumLoops(), 1u);
  EXPECT_EQ(generic.getNumDpsInputs(), 1u);
  EXPECT_EQ(generic.getNumDpsInits(), 1u);

  Block &body = generic.getRegion().front();
  ASSERT_EQ(body.getNumArguments(), 2u);
  EXPECT_TRUE(isa<math::Exp2Op>(body.front()));
  EXPECT_TRUE(isa<linalg::YieldOp>(body.back()));
  EXPECT_TRUE(succeeded(verify(payload.get())));
}

TEST_F(LiftToLinalgTest, LiftsBinaryFloatOp) {
  auto payload = parse(kBinaryPayload);
  ASSERT_TRUE(payload.get());

  ASSERT_TRUE(succeeded(runEngine(*payload)));
  linalg::GenericOp generic =
      getOnlyGeneric(lookupFunction(*payload, "binary"));
  ASSERT_TRUE(generic);
  EXPECT_EQ(generic.getNumDpsInputs(), 2u);

  Block &body = generic.getRegion().front();
  auto add = dyn_cast<arith::AddFOp>(body.front());
  ASSERT_TRUE(add);
  EXPECT_EQ(add.getLhs().getType(), add.getResult().getType());
  EXPECT_TRUE(succeeded(verify(payload.get())));
}

TEST_F(LiftToLinalgTest, LiftsMultiResultOp) {
  auto payload = parse(kMulExtPayload);
  ASSERT_TRUE(payload.get());

  ASSERT_TRUE(succeeded(runEngine(*payload)));
  linalg::GenericOp generic =
      getOnlyGeneric(lookupFunction(*payload, "mulext"));
  ASSERT_TRUE(generic);
  EXPECT_EQ(generic.getNumResults(), 2u);
  EXPECT_EQ(generic.getNumDpsInits(), 2u);

  Block &body = generic.getRegion().front();
  EXPECT_TRUE(isa<arith::MulSIExtendedOp>(body.front()));
  EXPECT_TRUE(succeeded(verify(payload.get())));
}

TEST_F(LiftToLinalgTest, LiftsIsInfToCmpF) {
  auto payload = parse(kIsInfPayload);
  ASSERT_TRUE(payload.get());

  ASSERT_TRUE(succeeded(runEngine(*payload)));
  linalg::GenericOp generic = getOnlyGeneric(lookupFunction(*payload, "isinf"));
  ASSERT_TRUE(generic);

  Block &body = generic.getRegion().front();
  auto constant = dyn_cast<arith::ConstantOp>(body.front());
  ASSERT_TRUE(constant);
  auto inf = dyn_cast<FloatAttr>(constant.getValue());
  ASSERT_TRUE(inf);
  EXPECT_TRUE(inf.getValue().isInfinity());

  arith::CmpFOp compare;
  for (Operation &op : body) {
    if (auto candidate = dyn_cast<arith::CmpFOp>(op)) {
      compare = candidate;
      break;
    }
  }
  ASSERT_TRUE(compare);
  EXPECT_EQ(compare.getPredicate(), arith::CmpFPredicate::OEQ);
  EXPECT_TRUE(succeeded(verify(payload.get())));
}

TEST_F(LiftToLinalgTest, LiftsScalarOperand) {
  auto payload = parse(kScalarOperandPayload);
  ASSERT_TRUE(payload.get());

  ASSERT_TRUE(succeeded(runEngine(*payload)));
  linalg::GenericOp generic =
      getOnlyGeneric(lookupFunction(*payload, "scalar"));
  ASSERT_TRUE(generic);
  EXPECT_EQ(generic.getNumDpsInputs(), 2u);

  AffineMap scalarMap = generic.getIndexingMapsArray()[1];
  EXPECT_TRUE(scalarMap.getResults().empty());
  EXPECT_TRUE(succeeded(verify(payload.get())));
}

TEST_F(LiftToLinalgTest, AcceptsEmptyAndGlueBodies) {
  auto payload = parse(kEmptyPayload);
  ASSERT_TRUE(payload.get());
  ASSERT_TRUE(succeeded(runEngine(*payload)));

  auto glue = parse(kGluePayload);
  ASSERT_TRUE(glue.get());
  ASSERT_TRUE(succeeded(runEngine(*glue)));
  func::FuncOp function = lookupFunction(*glue, "glue");
  EXPECT_FALSE(getOnlyGeneric(function));
  function.walk(
      [](Operation *op) { EXPECT_FALSE(isa<linalg::GenericOp>(op)); });
  EXPECT_TRUE(succeeded(verify(glue.get())));
}

TEST_F(LiftToLinalgTest, RejectsMemRefForm) {
  auto payload = parse(kMemRefPayload);
  ASSERT_TRUE(payload.get());

  std::string error;
  EXPECT_TRUE(failed(runEngine(*payload, error)));
  EXPECT_NE(error.find("requires tensor results"), std::string::npos);
}

TEST_F(LiftToLinalgTest, LiftsInlineBroadcast) {
  auto payload = parse(kBroadcastPayload);
  ASSERT_TRUE(payload.get());

  ASSERT_TRUE(succeeded(runEngine(*payload)));
  linalg::GenericOp generic =
      getOnlyGeneric(lookupFunction(*payload, "broadcast"));
  ASSERT_TRUE(generic);
  ASSERT_EQ(generic.getIndexingMapsArray().size(), 3u);

  AffineMap inputMap = generic.getIndexingMapsArray().front();
  ASSERT_EQ(inputMap.getNumResults(), 2u);
  EXPECT_EQ(inputMap.getResult(0), getAffineDimExpr(0, context.get()));
  EXPECT_EQ(inputMap.getResult(1), getAffineConstantExpr(0, context.get()));
  EXPECT_TRUE(succeeded(verify(payload.get())));
}

TEST_F(LiftToLinalgTest, RejectsInvalidBroadcast) {
  auto payload = parse(kBadBroadcastPayload);
  ASSERT_TRUE(payload.get());

  std::string error;
  EXPECT_TRUE(failed(runEngine(*payload, error)));
  EXPECT_NE(error.find("broadcast dim must be 1 or match the output"),
            std::string::npos);
}

TEST_F(LiftToLinalgTest, LiftsInlineTranspose) {
  auto payload = parse(kTransposePayload);
  ASSERT_TRUE(payload.get());

  ASSERT_TRUE(succeeded(runEngine(*payload)));
  linalg::GenericOp generic =
      getOnlyGeneric(lookupFunction(*payload, "transpose"));
  ASSERT_TRUE(generic);
  ASSERT_EQ(generic.getIndexingMapsArray().size(), 3u);

  AffineMap inputMap = generic.getIndexingMapsArray().front();
  ASSERT_EQ(inputMap.getNumResults(), 2u);
  EXPECT_EQ(inputMap.getResult(0), getAffineDimExpr(1, context.get()));
  EXPECT_EQ(inputMap.getResult(1), getAffineDimExpr(0, context.get()));
  EXPECT_TRUE(succeeded(verify(payload.get())));
}

TEST_F(LiftToLinalgTest, RejectsInvalidTranspose) {
  auto payload = parse(kBadTransposePayload);
  ASSERT_TRUE(payload.get());

  std::string error;
  EXPECT_TRUE(failed(runEngine(*payload, error)));
  EXPECT_NE(error.find("transpose shapes do not match"), std::string::npos);
}

TEST_F(LiftToLinalgTest, RejectsExtraOperands) {
  auto payload = parse(kTempBufferPayload);
  ASSERT_TRUE(payload.get());

  std::string error;
  EXPECT_TRUE(failed(runEngine(*payload, error)));
  EXPECT_NE(error.find("unexpected extra operands"), std::string::npos);
}

TEST_F(LiftToLinalgTest, LeavesConcatUntouched) {
  auto payload = parse(kConcatPayload);
  ASSERT_TRUE(payload.get());

  ASSERT_TRUE(succeeded(runEngine(*payload)));
  func::FuncOp function = lookupFunction(*payload, "concat");
  EXPECT_TRUE(isa<hivm::VConcatOp>(function.getBody().front().front()));
  EXPECT_FALSE(getOnlyGeneric(function));
  EXPECT_TRUE(succeeded(verify(payload.get())));
}

TEST_F(LiftToLinalgTest, LiftOpPreservesFunctionAndCall) {
  auto payload = parse(kCallPayload);
  ASSERT_TRUE(payload.get());

  auto lifted = runLiftOp(
      *payload, lookupFunction(*payload, "vf").getOperation(), kLiftLibrary);
  ASSERT_TRUE(succeeded(lifted));
  ASSERT_EQ(lifted->size(), 1u);
  EXPECT_EQ(lifted->front(), lookupFunction(*payload, "vf").getOperation());

  func::FuncOp function = lookupFunction(*payload, "vf");
  EXPECT_TRUE(function->hasAttr("hivm.vector_function"));
  EXPECT_TRUE(function->hasAttr("no_inline"));
  EXPECT_TRUE(getOnlyGeneric(function));

  func::FuncOp caller = lookupFunction(*payload, "caller");
  EXPECT_TRUE(isa<func::CallOp>(caller.getBody().front().front()));
  EXPECT_TRUE(succeeded(verify(payload.get())));
}

TEST_F(LiftToLinalgTest, LiftOpRejectsNonFunction) {
  auto payload = parse(kCallPayload);
  ASSERT_TRUE(payload.get());

  EXPECT_TRUE(
      failed(runLiftOp(*payload, payload->getOperation(), kLiftLibrary)));
}

TEST_F(LiftToLinalgTest, LiftsVCastNumericBoundariesWithoutHFusion) {
  auto payload = parse(R"mlir(
    module {
      func.func @numeric_casts(%f: tensor<8xf32>, %finit: tensor<8xf32>,
                               %hinit: tensor<8xf16>, %i32init: tensor<8xi32>,
                               %i32in: tensor<8xi32>, %i8in: tensor<8xi8>,
                               %i8init: tensor<8xi8>, %b: tensor<8xi1>)
          -> (tensor<8xf16>, tensor<8xf32>, tensor<8xi32>, tensor<8xi8>,
              tensor<8xf16>, tensor<8xf32>) {
        // Float narrowing with saturation and ties-to-even (rint).
        %c0 = hivm.hir.vcast {enable_saturate = true, enable_overflow = true}
            ins(%f : tensor<8xf32>) outs(%hinit : tensor<8xf16>)
            round_mode = <rint> -> tensor<8xf16>
        // Same-type float rounding preserving floor semantics (negatives).
        %c1 = hivm.hir.vcast ins(%f : tensor<8xf32>) outs(%finit : tensor<8xf32>)
            round_mode = <floor> -> tensor<8xf32>
        // Float-to-signed-int with ties-away-from-zero (round).
        %c2 = hivm.hir.vcast ins(%f : tensor<8xf32>) outs(%i32init : tensor<8xi32>)
            round_mode = <round> cast = <cast_signed> -> tensor<8xi32>
        // Signed integer narrowing with overflow/wrap (truncwithoverflow).
        %c3 = hivm.hir.vcast {enable_saturate = false,
                              hivm.unsigned_mode = #hivm.unsigned_mode<si2si>}
            ins(%i32in : tensor<8xi32>) outs(%i8init : tensor<8xi8>)
            round_mode = <truncwithoverflow> -> tensor<8xi8>
        // Unsigned int-to-float conversion uses arith.uitofp.
        %c4 = hivm.hir.vcast ins(%i8in : tensor<8xi8>) outs(%hinit : tensor<8xf16>)
            round_mode = <rint> cast = <cast_unsigned> -> tensor<8xf16>
        // i1 -> f32 must treat i1 as unsigned {0, 1}, not signed {0, -1}.
        %c5 = hivm.hir.vcast ins(%b : tensor<8xi1>) outs(%finit : tensor<8xf32>)
            round_mode = <rint> -> tensor<8xf32>
        return %c0, %c1, %c2, %c3, %c4, %c5
            : tensor<8xf16>, tensor<8xf32>, tensor<8xi32>, tensor<8xi8>,
              tensor<8xf16>, tensor<8xf32>
      }
    }
  )mlir");
  ASSERT_TRUE(payload.get());

  std::string error;
  ASSERT_TRUE(succeeded(runEngine(*payload, error))) << error;
  ASSERT_TRUE(succeeded(verify(payload.get())));

  func::FuncOp function = lookupFunction(*payload, "numeric_casts");
  bool sawTruncF = false;
  bool sawMathRoundFloor = false;
  bool sawFPToSIRound = false;
  bool sawTruncIWrap = false;
  bool sawU8ToF16 = false;
  bool sawBoolSelect = false;

  function.walk([&](Operation *op) {
    EXPECT_FALSE(isa<hivm::VCastOp>(op));
    if (auto cast = dyn_cast<hivm::DeviceCastOp>(op)) {
      EXPECT_EQ(cast.getRoundMode(), hivm::RoundMode::RINT);
      EXPECT_TRUE(cast.getEnableSaturate());
      sawTruncF = true;
    } else if (isa<math::FloorOp>(op)) {
      sawMathRoundFloor = true;
    } else if (auto fpToSI = dyn_cast<arith::FPToSIOp>(op)) {
      EXPECT_TRUE(fpToSI.getIn().getDefiningOp<math::RoundOp>());
      sawFPToSIRound = true;
    } else if (isa<arith::TruncIOp>(op)) {
      sawTruncIWrap = true;
    } else if (auto uiToFP = dyn_cast<arith::UIToFPOp>(op)) {
      if (uiToFP.getIn().getType().isInteger(8) && uiToFP.getType().isF16())
        sawU8ToF16 = true;
    } else if (auto select = dyn_cast<arith::SelectOp>(op)) {
      if (select.getCondition().getType().isInteger(1) &&
          select.getType().isF32())
        sawBoolSelect = true;
    }
  });

  EXPECT_TRUE(sawTruncF);
  EXPECT_TRUE(sawMathRoundFloor);
  EXPECT_TRUE(sawFPToSIRound);
  EXPECT_TRUE(sawTruncIWrap);
  EXPECT_TRUE(sawU8ToF16);
  EXPECT_TRUE(sawBoolSelect);
}

TEST_F(LiftToLinalgTest, EmitNumericScalarCastPreservesAllBoundaries) {
  auto module = parse(R"mlir(
    module {
      func.func @scalar_boundaries(%f: f32, %i32v: i32, %b: i1) {
        return
      }
    }
  )mlir");
  ASSERT_TRUE(module.get());

  func::FuncOp fn = lookupFunction(*module, "scalar_boundaries");
  OpBuilder builder(fn.getBody().front().getTerminator());
  Location loc = fn.getLoc();
  Value fVal = fn.getArgument(0);
  Value i32Val = fn.getArgument(1);
  Value bVal = fn.getArgument(2);

  // Clipping happens before truncation, using a comparison in the source
  // domain. Both bounds are observable when a signed i32 becomes unsigned i8.
  hivm::NumericCastSemantics clip;
  clip.enableSaturate = true;
  clip.unsignedMode = hivm::UnsignedMode::UI2SI;
  auto ui2si = hivm::emitNumericScalarCast(builder, loc, i32Val,
                                           builder.getI8Type(), clip);
  ASSERT_TRUE(succeeded(ui2si));
  auto narrow = ui2si->getDefiningOp<arith::TruncIOp>();
  ASSERT_TRUE(narrow);
  EXPECT_TRUE(narrow.getIn().getDefiningOp<arith::MinUIOp>());

  clip.unsignedMode = hivm::UnsignedMode::SI2UI;
  auto si2ui = hivm::emitNumericScalarCast(builder, loc, i32Val,
                                           builder.getI8Type(), clip);
  ASSERT_TRUE(succeeded(si2ui));
  narrow = si2ui->getDefiningOp<arith::TruncIOp>();
  ASSERT_TRUE(narrow);
  auto ceiling = narrow.getIn().getDefiningOp<arith::MinSIOp>();
  ASSERT_TRUE(ceiling);
  EXPECT_TRUE(ceiling.getLhs().getDefiningOp<arith::MaxSIOp>());

  clip.enableSaturate = false;
  auto wrapped = hivm::emitNumericScalarCast(builder, loc, i32Val,
                                             builder.getI8Type(), clip);
  ASSERT_TRUE(succeeded(wrapped));
  narrow = wrapped->getDefiningOp<arith::TruncIOp>();
  ASSERT_TRUE(narrow);
  EXPECT_EQ(narrow.getIn(), i32Val);

  // Bitcast preserves raw bits via arith.bitcast.
  hivm::NumericCastSemantics bitcastSem;
  bitcastSem.castFn = hivm::TypeFn::bitcast;
  auto resBitcast = hivm::emitNumericScalarCast(
      builder, loc, fVal, builder.getI32Type(), bitcastSem);
  ASSERT_TRUE(succeeded(resBitcast));
  EXPECT_TRUE(isa<arith::BitcastOp>(resBitcast->getDefiningOp()));

  // i1 widening to integer treats i1 as unsigned {0, 1}.
  hivm::NumericCastSemantics boolWiden;
  boolWiden.roundMode = hivm::RoundMode::RINT;
  auto resBoolToI32 = hivm::emitNumericScalarCast(
      builder, loc, bVal, builder.getI32Type(), boolWiden);
  ASSERT_TRUE(succeeded(resBoolToI32));
  EXPECT_TRUE(isa<arith::ExtUIOp>(resBoolToI32->getDefiningOp()));

  ASSERT_TRUE(succeeded(verify(module.get())));
}

TEST_F(LiftToLinalgTest, ConstantFoldingAgreesWithCastValues) {
  auto payload = parse(R"mlir(
    module {
      func.func @folded() -> (f32, f32, f32, f32, i8, i8, i1, i1) {
        %f = arith.constant 0.0 : f32
        %i = arith.constant 0 : i8
        %b = arith.constant false
        return %f, %f, %f, %f, %i, %i, %b, %b : f32, f32, f32, f32, i8, i8, i1, i1
      }
    })mlir");
  ASSERT_TRUE(payload);
  auto fn = lookupFunction(*payload, "folded");
  auto ret = cast<func::ReturnOp>(fn.front().getTerminator());
  OpBuilder b(ret);
  auto loc = ret.getLoc();
  auto fp = [&](double n) -> Value {
    return b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(n));
  };
  auto integer = b.create<arith::ConstantOp>(loc, b.getI8IntegerAttr(-1));
  SmallVector<Value> results;
  hivm::NumericCastSemantics modes;
  for (auto [input, mode] : {std::pair{2.5, hivm::RoundMode::RINT},
                             std::pair{-2.5, hivm::RoundMode::ROUND},
                             std::pair{1.75, hivm::RoundMode::FLOOR},
                             std::pair{-1.75, hivm::RoundMode::CEIL}}) {
    modes.roundMode = mode;
    auto r =
        hivm::emitNumericScalarCast(b, loc, fp(input), b.getF32Type(), modes);
    ASSERT_TRUE(succeeded(r));
    results.push_back(*r);
  }
  modes.enableSaturate = true;
  for (auto mode : {hivm::UnsignedMode::UI2SI, hivm::UnsignedMode::SI2UI}) {
    modes.unsignedMode = mode;
    auto r = hivm::emitNumericScalarCast(b, loc, integer, b.getI8Type(), modes);
    ASSERT_TRUE(succeeded(r));
    results.push_back(*r);
  }
  for (double v : {std::numeric_limits<double>::quiet_NaN(), -0.0}) {
    auto r = hivm::emitNumericScalarCast(b, loc, fp(v), b.getI1Type(), modes);
    ASSERT_TRUE(succeeded(r));
    results.push_back(*r);
  }
  ret->setOperands(results);
  ASSERT_TRUE(
      succeeded(applyPatternsGreedily(fn, RewritePatternSet(b.getContext()))));
  for (auto [i, expected] :
       llvm::enumerate(SmallVector<double>{2, -3, 1, -1})) {
    auto value = ret.getOperand(i).getDefiningOp<arith::ConstantOp>();
    ASSERT_TRUE(value);
    EXPECT_EQ(cast<FloatAttr>(value.getValue()).getValueAsDouble(), expected);
  }
  for (auto [i, expected] :
       llvm::enumerate(SmallVector<uint64_t>{127, 0, 1, 0})) {
    auto value = ret.getOperand(i + 4).getDefiningOp<arith::ConstantOp>();
    ASSERT_TRUE(value);
    EXPECT_EQ(cast<IntegerAttr>(value.getValue()).getValue().getZExtValue(),
              expected);
  }
}

TEST_F(LiftToLinalgTest, UnrollsTaggedReductionsWithoutHFusion) {
  auto payload = parse(R"mlir(
    module {
      func.func @reductions(%a: tensor<8xf16>, %pinit: tensor<1xf16>,
                            %sinit: tensor<1xf16>)
          -> (tensor<1xf16>, tensor<1xf16>) {
        %prod = hivm.hir.vreduce<prod> ins(%a : tensor<8xf16>)
            outs(%pinit : tensor<1xf16>) reduce_dims = [0] -> tensor<1xf16>
        %sum = hivm.hir.vreduce<sum> ins(%a : tensor<8xf16>)
            outs(%sinit : tensor<1xf16>) reduce_dims = [0] -> tensor<1xf16>
        return %prod, %sum : tensor<1xf16>, tensor<1xf16>
      }
    }
  )mlir");
  ASSERT_TRUE(payload.get());

  std::string error;
  ASSERT_TRUE(succeeded(runEngine(*payload, error))) << error;
  func::FuncOp function = lookupFunction(*payload, "reductions");

  // Only prod is tagged for scalarization; sum stays as a vectorizable reduce.
  ASSERT_TRUE(succeeded(hivm::unrollGenericReductions(
      {function}, /*onlyScalarizeTagged=*/true, error)))
      << error;
  ASSERT_TRUE(succeeded(verify(payload.get())));

  unsigned remainingReduces = 0;
  bool sawF32Promote = false;
  bool sawF32Mul = false;
  bool sawTruncBackToF16 = false;
  function.walk([&](Operation *op) {
    if (auto red = dyn_cast<linalg::ReduceOp>(op)) {
      ++remainingReduces;
      EXPECT_FALSE(red->hasAttr(hivm::kForceScalarizeReduceAttr));
    }
    if (auto ext = dyn_cast<arith::ExtFOp>(op)) {
      if (ext.getIn().getType().isF16() && ext.getType().isF32())
        sawF32Promote = true;
    }
    if (auto mul = dyn_cast<arith::MulFOp>(op)) {
      if (mul.getType().isF32())
        sawF32Mul = true;
    }
    if (auto trunc = dyn_cast<arith::TruncFOp>(op)) {
      if (trunc.getIn().getType().isF32() && trunc.getType().isF16())
        sawTruncBackToF16 = true;
    }
  });
  EXPECT_EQ(remainingReduces, 1u);
  EXPECT_TRUE(sawF32Promote);
  EXPECT_TRUE(sawF32Mul);
  EXPECT_TRUE(sawTruncBackToF16);
}

TEST_F(LiftToLinalgTest, UnrollGenericTransformOpExecutesWithoutHFusion) {
  auto payload = parse(R"mlir(
    module {
      func.func @prod_reduce(%a: tensor<8xf32>, %init: tensor<1xf32>)
          -> tensor<1xf32> {
        %prod = hivm.hir.vreduce<prod> ins(%a : tensor<8xf32>)
            outs(%init : tensor<1xf32>) reduce_dims = [0] -> tensor<1xf32>
        return %prod : tensor<1xf32>
      }
    }
  )mlir");
  ASSERT_TRUE(payload.get());

  auto library = parse(R"mlir(
    module attributes {transform.with_named_sequence} {
      transform.named_sequence @entry(%root: !transform.any_op)
          -> !transform.any_op {
        %lifted = transform.hivm.lift_to_linalg %root
            : (!transform.any_op) -> !transform.any_op
        %unrolled = transform.hivm.unroll_generic %lifted
            {only_scalarize_tagged = true}
            : (!transform.any_op) -> !transform.any_op
        transform.yield %unrolled : !transform.any_op
      }
    }
  )mlir");
  ASSERT_TRUE(library.get());

  auto entry = library->lookupSymbol<transform::NamedSequenceOp>("entry");
  ASSERT_TRUE(entry);
  func::FuncOp target = lookupFunction(*payload, "prod_reduce");
  transform::TransformState state =
      transform::detail::makeTransformStateForTesting(&entry.getBody(),
                                                      payload->getOperation());
  Block &body = entry.getBody().front();
  ASSERT_TRUE(succeeded(mapEntryRoot(body, target.getOperation(), state)));
  ASSERT_TRUE(succeeded(applyBody(body, state)));
  ASSERT_TRUE(succeeded(verify(payload.get())));

  bool hasReduce = false;
  bool hasFor = false;
  target.walk([&](linalg::ReduceOp) { hasReduce = true; });
  target.walk([&](scf::ForOp) { hasFor = true; });
  EXPECT_FALSE(hasReduce);
  EXPECT_TRUE(hasFor);
}

} // namespace
