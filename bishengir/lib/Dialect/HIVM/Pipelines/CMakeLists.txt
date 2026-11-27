add_bishengir_dialect_library(BiShengIRHIVMPipelines
  ConvertToHIVMPipeline.cpp
  HIVMBufferizationPipeline.cpp
  HIVMPipelines.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/bishengir/Dialect/HIVM

  LINK_LIBS PUBLIC
  BiShengIRBufferizationTransforms
  BiShengIRDeviceBufferization
  BiShengIRToHIVM
  BiShengIRCompatHFusion
  BiShengIRDevicePipelineCommon
  BiShengIRHIVMTransforms
  BiShengIRVectorFunction
  BiShengIRDeviceSynchronization
  BiShengIRMathExtDialect
  BiShengIRMemRefTransforms
  BiShengIRProtonToHIVM
  BiShengIRSCFTransforms
  BiShengIRTensorToHIVM
  BiShengIRTensorViewToHIVM
  BiShengIRTensorViewTransforms
  BiShengIRTensorTransforms
  BiShengIRTransform
  MLIRArithDialect
  MLIRBufferizationTransforms
  MLIRFuncDialect
  MLIRMathDialect
  MLIRMemRefDialect
  MLIRMemRefTransforms
  MLIRPass
  MLIRTransforms
)

add_subdirectory(Common)
add_subdirectory(regbase)
add_subdirectory(v2)
