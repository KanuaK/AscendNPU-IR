add_bishengir_conversion_library(BiShengIRHFusionToHIVM
  HFusionToHIVM.cpp
  Utils.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/IR

  DEPENDS
  BiShengIRConversionPassIncGen

  LINK_LIBS PUBLIC
  BiShengIRAnnotationDialect
  BiShengIRCompatHFusion
  BiShengIRHACCUtils
  BiShengIRHFusionDialect
  BiShengIRHIVMDialect
  BiShengIRToHIVM
  MLIRFuncDialect
  MLIRIR
  MLIRLinalgDialect
  MLIRTransforms
)
