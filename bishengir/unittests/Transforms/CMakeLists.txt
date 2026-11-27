add_subdirectory(Schedule)
add_subdirectory(Device)

add_bishengir_unittest(BiShengIRStageBuilderTests
  StageBuildersTest.cpp
)

target_link_libraries(BiShengIRStageBuilderTests PRIVATE
  BiShengIRDeviceBufferization
  BiShengIRDeviceMovement
  BiShengIRDeviceSynchronization
  BiShengIRGraphTransforms
  BiShengIRHostTiling
  MLIRPass
)
add_subdirectory(Memory)
