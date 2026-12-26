// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 (the "License").

#include <gtest/gtest.h>
#include <cstdint>
#include <stdexcept>
#include "haar_dwt1d_tiling_core.h"

namespace {
constexpr uint64_t kUb = 192U * 1024U;

TEST(HaarDwt1dTilingTest, RejectsZeroVectorCores)
{
    EXPECT_EQ(calc_haar_dwt1d_tiling_params(2, 17, kUb, 0).blocks, 0U);
}

TEST(HaarDwt1dTilingTest, OddLength)
{
    const auto t = calc_haar_dwt1d_tiling_params(3, 5, kUb, 48);
    EXPECT_EQ(t.fullPairs, 2U);
    EXPECT_EQ(t.outLen, 3U);
    EXPECT_EQ(t.totalOut, 9U);
    EXPECT_EQ(t.blocks, 1U);
}

TEST(HaarDwt1dTilingTest, CacheLineAlignedTail)
{
    const auto t = calc_haar_dwt1d_tiling_params(3, 8194, kUb, 8);
    ASSERT_GT(t.blocks, 1U);
    EXPECT_LE(t.blocks, 8U);
    EXPECT_EQ(t.blockFactor % haar::kElementsPerGmCacheLine, 0U);
    EXPECT_LT((t.blocks - 1) * t.blockFactor, t.totalOut);
    EXPECT_GE(t.blocks * t.blockFactor, t.totalOut);
}

TEST(HaarDwt1dTilingTest, EmptyOrSmallUb)
{
    EXPECT_EQ(calc_haar_dwt1d_tiling_params(1, 0, kUb, 8).blocks, 0U);
    EXPECT_EQ(calc_haar_dwt1d_tiling_params(1, 1, haar::kUbEnvelopeBytes - 1, 8).blocks, 0U);
}
} // namespace
