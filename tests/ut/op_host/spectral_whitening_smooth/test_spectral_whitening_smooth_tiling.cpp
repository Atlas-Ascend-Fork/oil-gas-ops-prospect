// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 (the "License").

#include <gtest/gtest.h>
#include <cstdint>
#include <stdexcept>
#include "spectral_whitening_smooth_tiling_core.h"

namespace {
using namespace whitening;
constexpr uint64_t kUb = 192U * 1024U;

TEST(SpectralWhiteningSmoothTilingTest, RejectsZeroVectorCores)
{
    EXPECT_EQ(CalcSpectralWhiteningSmoothTiling(1, 7, 3, 1e-5F, kUb, 0).blockDim, 0);
}

TEST(SpectralWhiteningSmoothTilingTest, UnitWindow)
{
    const auto t = CalcSpectralWhiteningSmoothTiling(3, kOutputTile + 1, 1, 1e-5F, kUb, 4);
    EXPECT_EQ(t.mode, static_cast<int32_t>(KernelMode::kWindowOne));
    EXPECT_EQ(t.tasksPerRow, 2);
    EXPECT_EQ(t.blockDim, 4);
}

TEST(SpectralWhiteningSmoothTilingTest, DirectToPrefix)
{
    const auto direct = CalcSpectralWhiteningSmoothTiling(4, kOutputTile + 1, 9, 1e-6F, kUb, 40);
    EXPECT_EQ(direct.mode, static_cast<int32_t>(KernelMode::kDirectWindow));
    EXPECT_EQ(direct.tasksPerRow, 2);
    EXPECT_EQ(direct.prefixCapacity, 0);
    const auto prefix = CalcSpectralWhiteningSmoothTiling(4, kOutputTile + 1, 11, 1e-6F, kUb, 40);
    EXPECT_EQ(prefix.mode, static_cast<int32_t>(KernelMode::kHaloPrefix));
    EXPECT_GE(prefix.prefixCapacity, prefix.pairCapacity + kPrefixPad);
}

TEST(SpectralWhiteningSmoothTilingTest, PaddedShortRowAndStreamingChunk)
{
    const auto shortRow = CalcSpectralWhiteningSmoothTiling(1, 17, 31, 1e-6F, kUb, 8);
    ASSERT_EQ(shortRow.mode, static_cast<int32_t>(KernelMode::kHaloPrefix));
    EXPECT_GE(shortRow.prefixCapacity, 17 + 30 + kPrefixPad);
    const auto wide = CalcSpectralWhiteningSmoothTiling(1, 8192, 4095, 1e-6F, kUb, 8);
    ASSERT_EQ(wide.mode, static_cast<int32_t>(KernelMode::kStreaming));
    EXPECT_GE(wide.prefixCapacity, wide.tileLen + wide.streamChunk - 1 + kPrefixPad);
}

TEST(SpectralWhiteningSmoothTilingTest, FullWindow)
{
    const auto t = CalcSpectralWhiteningSmoothTiling(2, 7, 31, 1e-5F, kUb, 4);
    EXPECT_EQ(t.mode, static_cast<int32_t>(KernelMode::kUniformWindow));
    EXPECT_EQ(t.tasksPerRow, 1);
    EXPECT_EQ(t.blockDim, 2);
}

TEST(SpectralWhiteningSmoothTilingTest, InvalidWindowAndResources)
{
    EXPECT_EQ(CalcSpectralWhiteningSmoothTiling(1, 7, 2, 1e-5F, kUb, 1).blockDim, 0);
    EXPECT_EQ(CalcSpectralWhiteningSmoothTiling(1, 7, 3, 0, kUb, 1).blockDim, 0);
    EXPECT_EQ(CalcSpectralWhiteningSmoothTiling(1, 7, 3, 1e-5F, 0, 1).blockDim, 0);
}
} // namespace
