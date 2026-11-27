add_bishengir_conversion_library(BiShengIRTensorCompute
  TensorCompute.cpp
  ScalarLoops.cpp

  LINK_LIBS PUBLIC
  BiShengIRTensorDialect
  MLIRArithDialect
  MLIRAffineDialect
  MLIRArithUtils
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRTensorDialect
  MLIRLinalgDialect
  MLIRMathDialect
  MLIRTransformUtils
)
