add_bishengir_library(BiShengIRVectorFunction
  VectorFunction.cpp
  MergeVectorFunctions.cpp

  LINK_LIBS PUBLIC
  BiShengIRHACCUtils
  BiShengIRFunctionArguments
  BiShengIRHIVMDialect
  BiShengIRAnnotationDialect
  MLIRAnalysis
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRTensorDialect
  MLIRFuncDialect
  MLIRPass
)
