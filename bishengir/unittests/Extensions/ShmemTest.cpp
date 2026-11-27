//===- ShmemTest.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Extensions/Distributed/Shmem.h"
#include "gtest/gtest.h"

using namespace bishengir::distributed;

TEST(ShmemSymbols, CoreInheritanceAppliesOnlyToExactNotifySymbols) {
  EXPECT_TRUE(inheritsProducerCore("aclshmem_int8_p"));
  EXPECT_TRUE(inheritsProducerCore("aclshmemx_mte_quiet"));
  EXPECT_TRUE(inheritsProducerCore("aclshmem_atomic_add_uint64"));
  EXPECT_FALSE(inheritsProducerCore("aclshmem_int8_p_extra"));
  EXPECT_FALSE(inheritsProducerCore("aclshmemx_mte_get_nbi_int8"));
  EXPECT_FALSE(inheritsProducerCore("_mlir_ciface_aclshmem_fence"));
}

TEST(ShmemSymbols, OnlyPointerAndTokenFamiliesForwardLayout) {
  EXPECT_TRUE(forwardsOperandLayout("aclshmem_ptr"));
  EXPECT_TRUE(forwardsOperandLayout("aclshmem_ptr_i32"));
  EXPECT_TRUE(forwardsOperandLayout("aclshmem_consume_token_i16"));
  EXPECT_FALSE(forwardsOperandLayout("aclshmem_fence"));
  EXPECT_FALSE(forwardsOperandLayout("other_aclshmem_ptr"));
}

TEST(ShmemSymbols, RuntimeUsesTheLoweredCalleeSpelling) {
  EXPECT_TRUE(isShmemRuntimeCall("_mlir_ciface_aclshmem_ptr"));
  EXPECT_TRUE(isShmemRuntimeCall("_mlir_ciface_aclshmemx_mte_quiet"));
  EXPECT_FALSE(isShmemRuntimeCall("aclshmem_ptr"));
  EXPECT_FALSE(isShmemRuntimeCall("user_mlir_ciface_aclshmem"));
}
