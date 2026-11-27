add_bishengir_library(BiShengIRGraphCanonicalization
  PARTIAL_SOURCES_INTENDED
  GraphCanonicalization.cpp

  LINK_LIBS PUBLIC
  BiShengIRTensorTransforms
  BiShengIRTransform
  MLIRFuncDialect
  MLIRPass
  MLIRTransforms
)

add_bishengir_library(BiShengIRGraphTransforms
  PARTIAL_SOURCES_INTENDED
  KernelTransforms.cpp

  DEPENDS
  BiShengIRABITilingPassIncGen

  LINK_LIBS PUBLIC
  BiShengIRGraphCanonicalization
  BiShengIRHFusionTransforms
  BiShengIRArithToAffine
  BiShengIRTilingABI
  MLIRSCFTransforms
  MLIRFuncDialect
  MLIRPass
)
