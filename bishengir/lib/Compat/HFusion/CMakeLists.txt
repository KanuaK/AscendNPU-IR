add_bishengir_library(BiShengIRCompatHFusion
  CompilerInterfaces.cpp
  DeviceMapping.cpp
  Matmul.cpp
  Reduction.cpp

  ADDITIONAL_HEADER_DIRS
  ${BISHENGIR_MAIN_INCLUDE_DIR}/bishengir/Compat/HFusion

  LINK_LIBS PUBLIC
  BiShengIRAnnotationDialect
  BiShengIRDialectUtils
  BiShengIRHACCDialect
  BiShengIRHACCUtils
  BiShengIRHFusionDialect
  BiShengIRHFusionUtils
  BiShengIRHIVMDialect
  BiShengIRScopeDialect
  BiShengIRToHIVM
  MLIRArithDialect
  MLIRBufferizationDialect
  MLIRDestinationStyleOpInterface
  MLIRFuncDialect
  MLIRIR
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRTensorDialect
  MLIRTransforms
)
