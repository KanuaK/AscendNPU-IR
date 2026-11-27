add_bishengir_library(BiShengIRDeviceMovement
  PARTIAL_SOURCES_INTENDED
  DataMovement.cpp

  LINK_LIBS PUBLIC
  BiShengIRHIVMTransforms
  MLIRFuncDialect
  MLIRPass
  MLIRTransforms
)

add_bishengir_library(BiShengIRCorePartition
  PARTIAL_SOURCES_INTENDED
  CorePartition.cpp

  LINK_LIBS PUBLIC
  BiShengIRHACCUtils
  BiShengIRHIVMDialect
  MLIRFuncDialect
  MLIRIR
)
