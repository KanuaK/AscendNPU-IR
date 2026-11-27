set(LLVM_LINK_COMPONENTS Support)

add_bishengir_unittest(BiShengIRStoragePlanTests
  PARTIAL_SOURCES_INTENDED
  StoragePlanTest.cpp
)

target_link_libraries(BiShengIRStoragePlanTests PRIVATE
  BiShengIRMemoryTransforms
  MLIRSupport
)

target_link_options(BiShengIRStoragePlanTests PRIVATE -fuse-ld=lld)

if(TARGET check-bishengir)
  add_dependencies(check-bishengir run-BiShengIRStoragePlanTests)
endif()
