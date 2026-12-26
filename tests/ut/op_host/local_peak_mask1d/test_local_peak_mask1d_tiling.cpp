// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 (the "License").

#include <gtest/gtest.h>
#include <cstdint>
#include <stdexcept>
#include "local_peak_mask1d_tiling_core.h"

namespace {
using namespace local_peak;
constexpr uint64_t kUb = 192U * 1024U;

TEST(LocalPeakMask1dTilingTest, RejectsZeroVectorCores) { EXPECT_THROW(MakeTiling(1, 3, 0, kUb), std::runtime_error); }

TEST(LocalPeakMask1dTilingTest, ShortTrace)
{
    EXPECT_EQ(MakeTiling(4, 1, 8, kUb).blocks, 1U);
    EXPECT_EQ(MakeTiling(4, 2, 8, kUb).blocks, 1U);
}

TEST(LocalPeakMask1dTilingTest, InteriorTileBoundary)
{
    EXPECT_EQ(MakeTiling(3, kTileElements + 2, 8, kUb).blocks, 3U);
    EXPECT_EQ(MakeTiling(3, kTileElements + 3, 8, kUb).blocks, 6U);
    EXPECT_EQ(MakeTiling(3, kTileElements + 3, 4, kUb).blocks, 4U);
}

TEST(LocalPeakMask1dTilingTest, InvalidBounds)
{
    EXPECT_THROW(MakeTiling(0, 3, 1, kUb), std::invalid_argument);
    EXPECT_THROW(MakeTiling(UINT64_MAX, 3, 1, kUb), std::invalid_argument);
    EXPECT_THROW(MakeTiling(1, 3, 1, 0), std::runtime_error);
}
} // namespace
