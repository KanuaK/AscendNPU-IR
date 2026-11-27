file(GLOB VFFUSION_ANALYZER ${CMAKE_CURRENT_SOURCE_DIR}/VFFusionAnalyzer/*.cpp)
file(GLOB VFFUSION_KIND ${CMAKE_CURRENT_SOURCE_DIR}/VFFusionKind/*.cpp)
file(GLOB COSTMODEL_INFO ${CMAKE_CURRENT_SOURCE_DIR}/CostModelInfo/*.cpp)
file(GLOB Transforms ${CMAKE_CURRENT_SOURCE_DIR}/Transforms/*.cpp)

add_bishengir_dialect_library(BiShengIRVFFusion
  PARTIAL_SOURCES_INTENDED
  ${VFFUSION_ANALYZER}
  ${VFFUSION_KIND}
  ${COSTMODEL_INFO}
  ${Transforms}
  VFFusionPass.cpp
  VFUnionFind.cpp
  VFStackInfo.cpp
  Utils.cpp

  LINK_LIBS PUBLIC
  BiShengIRVFOutlining
  BiShengIRDialectUtils
  BiShengIRHACCDialect
  BiShengIRHACCUtils
  BiShengIRHFusionUtils
  MLIRArithDialect
  MLIRFuncDialect
  MLIRLLVMDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRTensorDialect
  MLIRPass
)

add_bishengir_library(BiShengIRVFOutlining
  PARTIAL_SOURCES_INTENDED
  VFFusionBlock.cpp
  VFFusionOutliner.cpp
  LINK_LIBS PUBLIC
  BiShengIRDialectUtils
  BiShengIRHACCDialect
  BiShengIRHACCUtils
  MLIRArithDialect
  MLIRFuncDialect
  MLIRIR
)
