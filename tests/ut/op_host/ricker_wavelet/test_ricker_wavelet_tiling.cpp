// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 (the "License").

#include <gtest/gtest.h>
#include <cstdint>
#include <stdexcept>
#include "ricker_wavelet_tiling_core.h"

namespace {
using namespace ricker;
constexpr uint64_t kUb = 192U * 1024U;

TEST(RickerWaveletTilingTest, RejectsZeroVectorCores)
{
    EXPECT_THROW(MakePlan(17, 1, 0, 1, 0, kUb), std::runtime_error);
}

TEST(RickerWaveletTilingTest, SignedParameters)
{
    const auto t = MakePlan(1, 25, -0.25, -2, 4, kUb);
    EXPECT_EQ(t.blocks, 1U);
    EXPECT_EQ(t.tiling.center_negative, 1U);
    EXPECT_FLOAT_EQ(t.tiling.amplitude, -2.0F);
    EXPECT_FLOAT_EQ(MakePlan(1, 25, 0, 1e6, 4, kUb).tiling.amplitude, 1e6F);
    EXPECT_FLOAT_EQ(MakePlan(1, 25, 0, -1e6, 4, kUb).tiling.amplitude, -1e6F);
    EXPECT_THROW(MakePlan(1, 25, 0, 1000001, 4, kUb), std::invalid_argument);
}

TEST(RickerWaveletTilingTest, TileTail)
{
    const auto t = MakePlan(2 * kTileElements + 1, 20, 0, 1, 2, kUb);
    EXPECT_EQ(t.tiling.tiles, 3U);
    EXPECT_EQ(t.blocks, 2U);
}

TEST(RickerWaveletTilingTest, InvalidParameters)
{
    EXPECT_THROW(MakePlan(0, 1, 0, 1, 1, kUb), std::invalid_argument);
    EXPECT_THROW(MakePlan(1, 0, 0, 1, 1, kUb), std::invalid_argument);
    EXPECT_THROW(MakePlan(1, 1, 0, 1, 1, 0), std::runtime_error);
}
} // namespace
