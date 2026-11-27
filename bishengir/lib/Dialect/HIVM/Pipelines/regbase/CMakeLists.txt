add_bishengir_dialect_library(BiShengIRHIVMRegbasePipelines
  HIVMRegbasePipelines.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/bishengir/Dialect/HIVM/Pipelines/regbase

  DEPENDS
  BiShengIRHIVMTransformsIncGen

  LINK_LIBS PUBLIC
  BiShengIRArithToAffine
  BiShengIRArithTransforms
  BiShengIRBufferizationTransforms
  BiShengIRDevicePipelineCommon
  BiShengIRHIVMPipelines
  BiShengIRHIVMTransforms
  BiShengIRVectorFunction
  BiShengIRDeviceSynchronization
  BiShengIRHIVMToStandard
  BiShengIRMemRefExtLowering
  BiShengIRMemRefTransforms
  BiShengIRPass
  BiShengIRSCFTransforms
  BiShengIRScopeTransforms
  BiShengIRTensorToHIVM
  BiShengIRTensorViewToHIVM
  BiShengIRProtonToHIVM
  BiShengIRTensorTransforms
  BiShengIRTransform
  BiShengIRVectorTransforms
  MLIRBufferizationTransforms
  MLIRFuncDialect
  MLIRGPUDialect
  MLIRGPUTransforms
  MLIRLinalgDialect
  MLIRLinalgTransforms
  MLIRMemRefTransforms
  MLIRPass
  MLIRSCFTransforms
  MLIRTransforms
)
