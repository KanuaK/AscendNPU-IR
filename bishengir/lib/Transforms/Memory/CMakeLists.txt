add_bishengir_library(BiShengIRMemoryTransforms
  StoragePlan.cpp
  StorageReuse.cpp

  ADDITIONAL_HEADER_DIRS
  ${BISHENGIR_MAIN_INCLUDE_DIR}/bishengir/Transforms/Memory

  LINK_COMPONENTS
  Support

  LINK_LIBS PUBLIC
  MLIRSupport
  MLIRIR
)
