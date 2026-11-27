add_subdirectory(Retry)

add_bishengir_library(BiShengIRCompilerInput
  InputPipeline.cpp

  LINK_LIBS PUBLIC
  BiShengIRTensorCompute
  BiShengIRToHIVM
  BiShengIRTritonKernelABI
  MLIRGPUDialect
  MLIRPass
  MLIRTransforms
)
