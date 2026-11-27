add_bishengir_unittest(BiShengIRCompilerInputTests
  InputPipelineTest.cpp
  TritonBufferOriginsTest.cpp
)
target_link_libraries(BiShengIRCompilerInputTests PRIVATE
  BiShengIRCompilerInput
  MLIRControlFlowDialect
  MLIRParser
  MLIRPass
)
