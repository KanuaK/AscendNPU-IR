#include "bishengir/Conversion/ProtonToHIVM/ProtonToHIVM.h"

#include <memory>
#include <string>

#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMProtonOps.h"
#include "bishengir/Extensions/Instrumentation/ProtonScopes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"


namespace bishengir::triton::proton::a5 {
#define GEN_PASS_DEF_CONVERTPROTONTOHIVM
#define GEN_PASS_DEF_GETPROTONMETADATA
#include "bishengir/Conversion/Passes.h.inc"
} // namespace bishengir::triton::proton::a5

using namespace mlir;

namespace bishengir::triton::proton::a5 {

namespace {

void attachMetadata(ModuleOp module,
                    ArrayRef<instrumentation::ProtonScope> scopes) {
  Builder builder{module.getContext()};
  SmallVector<Attribute> scopeAttrs;
  scopeAttrs.reserve(scopes.size());

  for (auto [logicalId, scope] : llvm::enumerate(scopes)) {
    uint32_t id = static_cast<uint32_t>(logicalId);
    scopeAttrs.push_back(builder.getDictionaryAttr(
        {builder.getNamedAttr("name", builder.getStringAttr(scope.name)),
         builder.getNamedAttr("parent_id",
                              builder.getI32IntegerAttr(scope.parentId)),
         builder.getNamedAttr(
             "start_region_id",
             builder.getI32IntegerAttr(hivm::proton::getStartRegionId(id))),
         builder.getNamedAttr(
             "end_region_id",
             builder.getI32IntegerAttr(hivm::proton::getEndRegionId(id)))}));
  }

  module->setAttr(
      "proton.metadata",
      builder.getDictionaryAttr(
          {builder.getNamedAttr(
               "format_version",
               builder.getI32IntegerAttr(
                   hivm::proton::kInstrumentationFormatVersion)),
           builder.getNamedAttr("scopes", builder.getArrayAttr(scopeAttrs))}));
}

class ConvertProtonToHIVMPass
    : public impl::ConvertProtonToHIVMBase<ConvertProtonToHIVMPass> {
public:
  void runOnOperation() override;
};

void ConvertProtonToHIVMPass::runOnOperation() {
  ModuleOp module = getOperation();
  // A5 only. On any other architecture this pass is a no-op.
  if (!hacc::utils::isAscend910_95(module)) {
    return;
  }

  auto plan = instrumentation::analyzeProtonScopes(module);
  if (failed(plan))
    return signalPassFailure();
  if (plan->boundaries.empty())
    return;

  for (auto [record, index] : plan->boundaries) {
    uint32_t wireId = record.getIsStart()
                          ? hivm::proton::getStartRegionId(index)
                          : hivm::proton::getEndRegionId(index);
    OpBuilder builder{record};
    Value regionId =
        builder.create<arith::ConstantIntOp>(record.getLoc(), wireId, 32);
    auto boundary = builder.create<hivm::CustomOp>(
        record.getLoc(), hivm::CustomOp::kBuiltinProtonScopeBoundaryName,
        ValueRange{regionId}, ValueRange{});
    boundary.setCoreType(hivm::TCoreType::CUBE_OR_VECTOR);
    boundary.setPipe(hivm::PIPE::PIPE_S);
    boundary.setVFMode(hivm::VFMode::SIMD);
    boundary.setInlineMode(hivm::InlineMode::AlwaysInline);
    if (!record.getIsStart() && plan->scopes[index].parentId < 0) {
      Value drain = builder.create<arith::ConstantIntOp>(
          record.getLoc(), hivm::proton::kOuterScopeDrain, 32);
      builder.clone(*boundary)->setOperand(0, drain);
    }
    record->erase();
  }

  attachMetadata(module, plan->scopes);
}

class GetProtonMetadataPass
    : public impl::GetProtonMetadataBase<GetProtonMetadataPass> {
public:
  explicit GetProtonMetadataPass(const GetProtonMetadataOptions &options);

  void runOnOperation() override;
};

GetProtonMetadataPass::GetProtonMetadataPass(
    const GetProtonMetadataOptions &options)
    : impl::GetProtonMetadataBase<GetProtonMetadataPass>(options) {}

void GetProtonMetadataPass::runOnOperation() {
  auto module = getOperation();
  auto proton = module->getAttrOfType<DictionaryAttr>("proton.metadata");
  if (!proton || protonMetadataOutput == "") {
    return;
  }

  auto formatVersion = proton.getAs<IntegerAttr>("format_version");
  auto scopes = proton.getAs<ArrayAttr>("scopes");
  if (!formatVersion || !scopes) {
    module.emitError("malformed Proton metadata"); /// TODO: raiify
    return signalPassFailure();
  }

  llvm::json::Array jsonScopes;
  for (auto attr : scopes) {
    auto scope = llvm::dyn_cast<DictionaryAttr>(attr);
    if (!scope) {
      module->emitError("malformed Proton scope metadata");
      return signalPassFailure();
    }

    auto name = scope.getAs<StringAttr>("name");
    auto parentId = scope.getAs<IntegerAttr>("parent_id");
    auto startRegionId = scope.getAs<IntegerAttr>("start_region_id");
    auto endRegionId = scope.getAs<IntegerAttr>("end_region_id");
    if (!name || !parentId || !startRegionId || !endRegionId) {
      module->emitError("malformed Proton scope metadata");
      return signalPassFailure();
    }

    jsonScopes.push_back(
        llvm::json::Object{/// TODO: remove explicit types in aggregates
                           {"name", name.getValue()},
                           {"parent_id", parentId.getInt()},
                           {"start_region_id", startRegionId.getInt()},
                           {"end_region_id", endRegionId.getInt()}});
  }

  llvm::json::Value json{llvm::json::Object{
      {"proton", llvm::json::Object{{"format_version", formatVersion.getInt()},
                                    {"scopes", std::move(jsonScopes)}}}}};

  if (protonMetadataOutput == "--") {
    llvm::outs() << json << "\n";
    return;
  }

  std::error_code ec;
  llvm::raw_fd_ostream os(protonMetadataOutput, ec);
  if (ec) {
    module->emitError("Failed to open Proton metadata output: ")
        << ec.message();
    return signalPassFailure();
  }

  os << json << "\n";
  os.close();
  if (os.has_error()) {
    module->emitError("Failed to write Proton metadata: ")
        << os.error().message();
    signalPassFailure();
  }
}

} // unnamed namespace

std::unique_ptr<mlir::Pass> createConvertProtonToHIVMPass() {
  return std::make_unique<ConvertProtonToHIVMPass>();
}

std::unique_ptr<mlir::Pass>
createGetProtonMetadataPass(const GetProtonMetadataOptions &options) {
  return std::make_unique<GetProtonMetadataPass>(options);
}

} // namespace bishengir::triton::proton::a5
