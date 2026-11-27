add_bishengir_library(BiShengIRCustomBindings
  Custom/OperandBindings.cpp

  LINK_LIBS PUBLIC
  MLIRIR
)

add_bishengir_library(BiShengIRShmemSymbols
  Distributed/Shmem.cpp

  LINK_COMPONENTS
  Support
)

# Standalone IR includes HIVM's custom-operation contracts and has no Proton passes.
if(BISHENGIR_BUILD_STANDALONE_IR_ONLY)
  return()
endif()

add_bishengir_library(BiShengIRProtonScopes
  Instrumentation/ProtonScopes.cpp

  DEPENDS
  ProtonAttrDefsIncGen
  ProtonTableGen

  LINK_LIBS PUBLIC
  MLIRFunctionInterfaces
  MLIRIR
  ProtonIR
)
