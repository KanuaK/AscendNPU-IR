add_bishengir_library(BiShengIRDeviceSynchronization
  Synchronization.cpp

  LINK_LIBS PUBLIC
  BiShengIRHIVMTransforms
  MLIRFuncDialect
  MLIRPass
)
