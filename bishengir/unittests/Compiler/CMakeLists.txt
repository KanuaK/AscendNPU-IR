add_bishengir_unittest(BiShengIRCompilerInputTests
  PARTIAL_SOURCES_INTENDED
  InputPipelineTest.cpp
  TritonBufferOriginsTest.cpp
)
target_link_libraries(BiShengIRCompilerInputTests PRIVATE
  BiShengIRCompilerInput
  MLIRControlFlowDialect
  MLIRParser
  MLIRPass
)

add_bishengir_unittest(BiShengIRCompilerRetryTests
  PARTIAL_SOURCES_INTENDED
  RetryTest.cpp
  CompileInvocationTest.cpp
)
target_link_libraries(BiShengIRCompilerRetryTests PRIVATE
  BiShengIRRetriablePassManager
  BiShengIRCompileConfigLib
  MLIRFuncDialect
  MLIRLLVMDialect
  MLIRParser
  MLIRPass
)

if(MLIR_ENABLE_EXECUTION_ENGINE)
  target_link_libraries(BiShengIRCompilerRetryTests PRIVATE BiShengIRExecutionEngineTransforms)
endif()
