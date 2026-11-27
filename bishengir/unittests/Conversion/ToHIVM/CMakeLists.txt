# Standalone standard Linalg-to-HIVM target: intentionally does NOT link
# BiShengIRCompatHFusion, BiShengIRHFusionToHIVM, or BiShengIRHFusionDialect.
add_bishengir_unittest(BiShengIRToHIVMStandaloneTests
  PARTIAL_SOURCES_INTENDED
  ToHIVMStandaloneDeviceMappingTest.cpp
)

target_link_libraries(BiShengIRToHIVMStandaloneTests PRIVATE
  BiShengIRAnnotationDialect
  BiShengIRHACCDialect
  BiShengIRHIVMDialect
  BiShengIRScopeDialect
  BiShengIRToHIVM
  MLIRAffineDialect
  MLIRArithDialect
  MLIRBufferizationDialect
  MLIRFuncDialect
  MLIRIR
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRParser
  MLIRSCFDialect
  MLIRTensorDialect
  MLIRTransforms
)

# The default bishengir link flags use lld-only options; keep this target
# linkable when the test binary is built directly from CMake.
target_link_options(BiShengIRToHIVMStandaloneTests PRIVATE -fuse-ld=lld)

if(TARGET check-bishengir)
  add_dependencies(check-bishengir run-BiShengIRToHIVMStandaloneTests)
endif()

# Mixed core + HFusion compat single-transaction conversion target.
add_bishengir_unittest(BiShengIRToHIVMMixedCompatTests
  PARTIAL_SOURCES_INTENDED
  ToHIVMMixedCompatDeviceMappingTest.cpp
)

target_link_libraries(BiShengIRToHIVMMixedCompatTests PRIVATE
  BiShengIRAnnotationDialect
  BiShengIRCompatHFusion
  BiShengIRHACCDialect
  BiShengIRHFusionDialect
  BiShengIRHIVMDialect
  BiShengIRScopeDialect
  BiShengIRToHIVM
  MLIRAffineDialect
  MLIRArithDialect
  MLIRBufferizationDialect
  MLIRFuncDialect
  MLIRIR
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRParser
  MLIRSCFDialect
  MLIRTensorDialect
  MLIRTransforms
)

target_link_options(BiShengIRToHIVMMixedCompatTests PRIVATE -fuse-ld=lld)

if(TARGET check-bishengir)
  add_dependencies(check-bishengir run-BiShengIRToHIVMMixedCompatTests)
endif()
