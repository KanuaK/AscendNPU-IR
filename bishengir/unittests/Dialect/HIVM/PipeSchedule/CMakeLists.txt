add_bishengir_unittest(BiShengIRHIVMMsTests
  MsDagBuilderTest.cpp
  MsPartitionerTest.cpp
  MSCostModelTest.cpp

  ../../../../lib/Dialect/HIVM/Utils/PipeSchedule/CostModel/MSCostModel.cpp
)

target_link_libraries(BiShengIRHIVMMsTests PRIVATE
  MLIRIR
  BiShengIRModuloSchedule
  MLIRArithDialect
  MLIRBufferizationDialect
  MLIRFuncDialect
  MLIRMemRefDialect
  MLIRParser
  MLIRSCFDialect
  MLIRTensorDialect
  BiShengIRAnnotationDialect
  BiShengIRHIVMDialect
  BiShengIRHIVMTransforms
  BiShengIRMemRefExtDialect
  BiShengIRScopeDialect
)
