add_bishengir_library(BiShengIRAccessAnalysis
  SliceOverlap.cpp
  BufferAliases.cpp

  ADDITIONAL_HEADER_DIRS
  ${BISHENGIR_MAIN_INCLUDE_DIR}/bishengir/Analysis/Access

  LINK_COMPONENTS
  Support

  LINK_LIBS PUBLIC
  MLIRDialectUtils
  MLIRIR
  MLIRValueBoundsOpInterface
)
