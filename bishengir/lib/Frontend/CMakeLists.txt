add_bishengir_library(BiShengIRTritonKernelABI
  TritonKernel.cpp

  LINK_LIBS PUBLIC
  BiShengIRDialectUtils
  BiShengIRHACCUtils
  BiShengIRHIVMDialect
  MLIRFuncDialect
  MLIRIR
)
