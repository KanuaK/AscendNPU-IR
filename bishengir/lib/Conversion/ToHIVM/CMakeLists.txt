add_bishengir_conversion_library(BiShengIRToHIVM
  DeviceMapping.cpp
  DeviceConversion.cpp
  FP8Cast.cpp
  Matmul.cpp
  Reduction.cpp
  Utils.cpp

  ADDITIONAL_HEADER_DIRS
  ${BISHENGIR_MAIN_INCLUDE_DIR}/bishengir/Conversion/ToHIVM

  LINK_LIBS PUBLIC
  BiShengIRAnnotationDialect
  BiShengIRHACCDialect
  BiShengIRTensorCompute
  BiShengIRHACCUtils
  MLIRPass
  BiShengIRHIVMDialect
  BiShengIRScopeDialect
  MLIRAffineDialect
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
