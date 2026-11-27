set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name BiShengIRABITiling)
add_public_tablegen_target(BiShengIRABITilingPassIncGen)
add_dependencies(mlir-headers BiShengIRABITilingPassIncGen)
