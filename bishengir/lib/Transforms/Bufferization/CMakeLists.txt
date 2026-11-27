add_bishengir_library(BiShengIRDeviceBufferization
  Bufferization.cpp

  LINK_LIBS PUBLIC
  BiShengIRBufferizationTransforms
  BiShengIRHIVMTransforms
  BiShengIRScopeTransforms
  BiShengIRTensorTransforms
  MLIRBufferizationTransforms
  MLIRFuncDialect
  MLIRPass
  MLIRTransforms
)
