add_bishengir_library(BiShengIRCompilerModule
  CompileInvocation.cpp
  ModuleResult.cpp

  PARTIAL_SOURCES_INTENDED

  LINK_LIBS PUBLIC
  MLIRBytecodeWriter
  MLIRIR
  MLIRParser
)

add_subdirectory(Retry)

add_bishengir_library(BiShengIRCompilerInput
  InputPipeline.cpp

  PARTIAL_SOURCES_INTENDED

  LINK_LIBS PUBLIC
  BiShengIRTensorCompute
  BiShengIRToHIVM
  BiShengIRTritonKernelABI
  MLIRGPUDialect
  MLIRPass
  MLIRTransforms
)
