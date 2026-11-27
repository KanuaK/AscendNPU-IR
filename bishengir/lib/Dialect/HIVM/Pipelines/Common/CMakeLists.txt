add_bishengir_library(BiShengIRDevicePipelineCommon
  KernelKindPasses.cpp
  DEPENDS
  BiShengIRHIVMTransformsIncGen
  LINK_LIBS PUBLIC
  BiShengIRHACCUtils
  BiShengIRHIVMTransforms
  BiShengIRPass
  MLIRFuncDialect
  MLIRPass
)
