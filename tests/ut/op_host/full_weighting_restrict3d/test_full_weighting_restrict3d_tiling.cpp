// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 (the "License").

#include <gtest/gtest.h>
#include <cstdint>
#include <stdexcept>
#include "full_weighting_restrict3d_tiling_core.h"

namespace {
using namespace fwr;
constexpr uint64_t kUb = 192U * 1024U;

TEST(FullWeightingRestrict3dTilingTest, PeriodicGrid)
{
    const auto t = MakeShapePlan(2, 3, 5, 7, kUb, 8);
    EXPECT_EQ(t.fine_depth, 6U);
    EXPECT_EQ(t.fine_height, 10U);
    EXPECT_EQ(t.fine_width, 14U);
    EXPECT_EQ(t.rows, 30U);
    EXPECT_EQ(t.blocks, 8U);
    EXPECT_EQ(t.block_rows, 4U);
}

TEST(FullWeightingRestrict3dTilingTest, WidthTail)
{
    const auto t = MakeShapePlan(1, 1, 1, kMaxTileWidth + 1, kUb, 48);
    EXPECT_EQ(t.blocks, 1U);
    EXPECT_EQ(t.tile_width, kMaxTileWidth);
    EXPECT_EQ(MakeShapePlan(1, 1, 1, 512, kUb, 48).tile_width, 512U);
    EXPECT_EQ(MakeShapePlan(1, 1, 1, 576, kUb, 48).fine_width, 1152U);
}

TEST(FullWeightingRestrict3dTilingTest, RejectsInsufficientResources)
{
    EXPECT_THROW(MakeShapePlan(0, 1, 1, 1, kUb, 1), std::invalid_argument);
    EXPECT_THROW(MakeShapePlan(1, 1, 1, 1, kMinimumUbBytes - 1, 1), std::invalid_argument);
    EXPECT_THROW(MakeShapePlan(1, 1, 1, 1, kUb, 0), std::invalid_argument);
}
} // namespace
