add_bishengir_unittest(BiShengIRCompilerInputTests
  InputPipelineTest.cpp
)
target_link_libraries(BiShengIRCompilerInputTests PRIVATE
  BiShengIRCompilerInput
  MLIRParser
  MLIRPass
)
