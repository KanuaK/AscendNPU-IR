add_bishengir_library(BiShengIRDeviceBufferization
  Bufferization.cpp

  LINK_LIBS PUBLIC
  BiShengIRBufferizationTransforms
  BiShengIRHIVMTransforms
  BiShengIRScopeTransforms
  BiShengIRVectorFunction
  BiShengIRTensorTransforms
  MLIRBufferizationTransforms
  MLIRFuncDialect
  MLIRPass
  MLIRTransforms
)
