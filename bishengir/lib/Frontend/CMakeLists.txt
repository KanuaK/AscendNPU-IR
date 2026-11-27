add_bishengir_library(BiShengIRTritonKernelABI
  TritonKernel.cpp
  ComputeHints.cpp

  LINK_LIBS PUBLIC
  BiShengIRDialectUtils
  BiShengIRHACCUtils
  BiShengIRHIVMDialect
  MLIRArithDialect
  MLIRLinalgDialect
  MLIRTensorDialect
  MLIRFuncDialect
  MLIRIR
)
