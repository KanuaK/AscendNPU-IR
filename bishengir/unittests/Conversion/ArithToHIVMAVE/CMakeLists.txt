add_bishengir_unittest(BiShengIRArithToHIVMAVENativeTests
  PARTIAL_SOURCES_INTENDED
  ArithToHIVMAVENativeTest.cpp
)

target_link_libraries(BiShengIRArithToHIVMAVENativeTests PRIVATE
  MLIRArithToHIVMAVE
  BiShengIRAnnotationDialect
  BiShengIRHACCDialect
  BiShengIRHIVMDialect
  MLIRAVEDialect
  MLIRAVEUtils
  MLIRArithDialect
  MLIRFuncDialect
  MLIRIR
  MLIRMathDialect
  MLIRMemRefDialect
  MLIRParser
  MLIRPass
  MLIRVectorDialect
)

target_link_options(BiShengIRArithToHIVMAVENativeTests PRIVATE -fuse-ld=lld)

if(TARGET check-bishengir)
  add_dependencies(check-bishengir run-BiShengIRArithToHIVMAVENativeTests)
endif()

add_bishengir_unittest(BiShengIRArithToHIVMAVECompatTests
  PARTIAL_SOURCES_INTENDED
  ArithToHIVMAVECompatTest.cpp
)

target_link_libraries(BiShengIRArithToHIVMAVECompatTests PRIVATE
  MLIRArithToHIVMAVE
  BiShengIRAnnotationDialect
  BiShengIRHACCDialect
  BiShengIRHFusionDialect
  BiShengIRHFusionTransforms
  BiShengIRHIVMDialect
  MLIRAVEDialect
  MLIRAVEUtils
  MLIRArithDialect
  MLIRFuncDialect
  MLIRIR
  MLIRMathDialect
  MLIRMemRefDialect
  MLIRParser
  MLIRPass
  MLIRVectorDialect
)

target_link_options(BiShengIRArithToHIVMAVECompatTests PRIVATE -fuse-ld=lld)

if(TARGET check-bishengir)
  add_dependencies(check-bishengir run-BiShengIRArithToHIVMAVECompatTests)
endif()
