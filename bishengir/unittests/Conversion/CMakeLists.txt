add_subdirectory(ToHIVM)

if(BISHENGIR_ENABLE_TRITON_COMPILE AND BSPUB_DAVINCI_BISHENGIR)
  add_subdirectory(TritonAscendGPUToLLVM)
endif()
add_subdirectory(ArithToHIVMAVE)
