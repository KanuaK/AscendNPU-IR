add_bishengir_unittest(BiShengIRCustomBindingsTests
  PARTIAL_SOURCES_INTENDED
  OperandBindingsTest.cpp
)
target_link_libraries(BiShengIRCustomBindingsTests PRIVATE
  BiShengIRCustomBindings
  MLIRIR
)

add_bishengir_unittest(BiShengIRShmemSymbolsTests
  PARTIAL_SOURCES_INTENDED
  ShmemTest.cpp
)
target_link_libraries(BiShengIRShmemSymbolsTests PRIVATE BiShengIRShmemSymbols)

if(NOT TARGET BiShengIRProtonScopes)
  return()
endif()

add_bishengir_unittest(BiShengIRProtonScopesTests
  PARTIAL_SOURCES_INTENDED
  ProtonScopesTest.cpp
)
target_link_libraries(BiShengIRProtonScopesTests PRIVATE
  BiShengIRProtonScopes
  MLIRFuncDialect
  MLIRParser
  MLIRSCFDialect
)
