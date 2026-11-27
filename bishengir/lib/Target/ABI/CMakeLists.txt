add_bishengir_library(BiShengIRTilingCallSites
  PARTIAL_SOURCES_INTENDED
  TilingCallSites.cpp

  LINK_LIBS PUBLIC
  BiShengIRHACCUtils
  MLIRFuncDialect
  MLIRIR
)

add_bishengir_library(BiShengIRTilingABI
  PARTIAL_SOURCES_INTENDED
  ConstantizeTilingData.cpp
  PackTilingData.cpp

  DEPENDS
  BiShengIRABITilingPassIncGen

  LINK_LIBS PUBLIC
  BiShengIRTilingCallSites
  BiShengIRAnnotationDialect
  BiShengIRDialectUtils
  BiShengIRHACCUtils
  BiShengIRTransform
  MLIRArithDialect
  MLIRArithUtils
  MLIRFuncDialect
  MLIRLLVMDialect
  MLIRMemRefDialect
  MLIRPass
  MLIRSCFDialect
)

add_bishengir_library(BiShengIRHostTiling
  PARTIAL_SOURCES_INTENDED
  Tiling.cpp

  DEPENDS
  BiShengIRABITilingPassIncGen

  LINK_LIBS PUBLIC
  BiShengIRArithToAffine
  BiShengIRGraphCanonicalization
  BiShengIRTilingABI
  MLIRPass
  MLIRSCFTransforms
)

add_bishengir_library(BiShengIRWorkspaceABI
  PARTIAL_SOURCES_INTENDED
  Workspace.cpp

  ADDITIONAL_HEADER_DIRS
  ${BISHENGIR_MAIN_INCLUDE_DIR}/bishengir/Target/ABI

  LINK_COMPONENTS
  Support

  LINK_LIBS PUBLIC
  MLIRSupport
)

add_bishengir_library(BiShengIRKernelWorkspace
  PARTIAL_SOURCES_INTENDED
  KernelWorkspace.cpp

  LINK_LIBS PUBLIC
  BiShengIRHACCUtils
  BiShengIRHIVMDialect
  MLIRArithDialect
  MLIRFuncDialect
)

add_bishengir_library(BiShengIRFunctionArguments
  PARTIAL_SOURCES_INTENDED
  FunctionArguments.cpp
  LINK_LIBS PUBLIC
  MLIRFuncDialect
  MLIRIR
)
