add_bishengir_library(BiShengIRDevicePipelineCommon
  HIVMPipelineBase.cpp
  KernelKindPasses.cpp
  DEPENDS
  BiShengIRHIVMTransformsIncGen
  LINK_LIBS PUBLIC
  BiShengIRArithToAffine
  BiShengIRHACCUtils
  BiShengIRHIVMTransforms
  BiShengIRMemRefTransforms
  BiShengIRPass
  BiShengIRSCFTransforms
  BiShengIRTransform
  MLIRFuncDialect
  MLIRPass
  MLIRSCFTransforms
  MLIRTransforms
)
