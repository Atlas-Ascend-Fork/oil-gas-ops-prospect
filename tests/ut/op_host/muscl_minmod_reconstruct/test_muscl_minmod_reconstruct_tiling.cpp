// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 (the "License").

#include <gtest/gtest.h>
#include <cstdint>
#include <stdexcept>
#include "muscl_minmod_reconstruct_tiling_core.h"

namespace {
using namespace muscl_minmod_owned;
constexpr uint64_t kUb = 192U * 1024U;

TEST(MusclMinmodReconstructTilingTest, SmallestPeriod)
{
    const auto t = MakeTiling(1, 3, 8, kUb);
    EXPECT_EQ(t.flat_runs, 1U);
    EXPECT_EQ(t.blocks, 1U);
}

TEST(MusclMinmodReconstructTilingTest, FlatRunTail)
{
    const auto t = MakeTiling(3, kRunElements + 1, 2, kUb);
    EXPECT_EQ(t.flat_runs, 4U);
    EXPECT_GE(t.blocks, 1U);
    EXPECT_LE(t.blocks, 2U);
}

TEST(MusclMinmodReconstructTilingTest, InvalidBounds)
{
    EXPECT_THROW(MakeTiling(2, 2, 1, kUb), std::invalid_argument);
    EXPECT_THROW(MakeTiling(1, 3, 0, kUb), std::runtime_error);
    EXPECT_THROW(MakeTiling(1, 3, 1, 0), std::runtime_error);
}
} // namespace
