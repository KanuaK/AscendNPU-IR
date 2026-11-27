set(LLVM_LINK_COMPONENTS Support)

add_bishengir_unittest(BiShengIRWorkspaceABITests
  PARTIAL_SOURCES_INTENDED
  WorkspaceTest.cpp
)

target_link_libraries(BiShengIRWorkspaceABITests PRIVATE
  BiShengIRWorkspaceABI
  MLIRSupport
)

target_link_options(BiShengIRWorkspaceABITests PRIVATE -fuse-ld=lld)

if(TARGET check-bishengir)
  add_dependencies(check-bishengir run-BiShengIRWorkspaceABITests)
endif()

add_bishengir_unittest(BiShengIRTilingABITests
  PARTIAL_SOURCES_INTENDED
  TilingTest.cpp
)
target_link_libraries(BiShengIRTilingABITests PRIVATE
  BiShengIRTilingABI
  MLIRParser
  MLIRPass
)
if(TARGET check-bishengir)
  add_dependencies(check-bishengir run-BiShengIRTilingABITests)
endif()
