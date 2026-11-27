add_bishengir_unittest(BiShengIRCorePartitionTests
  CorePartitionTest.cpp
)
target_link_libraries(BiShengIRCorePartitionTests PRIVATE
  BiShengIRCorePartition
  MLIRParser
)
