add_bishengir_dialect_library(BiShengIRHIVMV2Pipelines
  HIVMV2Pipelines.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/bishengir/Dialect/HIVM/Pipelines/v2

  LINK_LIBS PUBLIC
  BiShengIRBufferizationTransforms
  BiShengIRDeviceBufferization
  BiShengIRDeviceMovement
  BiShengIRDevicePipelineCommon
  BiShengIRHIVMTransforms
  BiShengIRVectorFunction
  BiShengIRDeviceSynchronization
  BiShengIRMemRefExtLowering
  BiShengIRMemRefTransforms
  BiShengIRSCFTransforms
  BiShengIRTensorViewToHIVM
  BiShengIRTransform
  MLIRBufferizationTransforms
  MLIRFuncDialect
  MLIRPass
  MLIRTransforms
)
