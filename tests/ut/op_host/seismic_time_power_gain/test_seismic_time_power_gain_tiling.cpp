// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 (the "License").

#include <gtest/gtest.h>
#include <cstdint>
#include <stdexcept>
#include "seismic_time_power_gain_tiling_core.h"

namespace {
using namespace seismic_gain;
constexpr uint64_t kUb = 192U * 1024U;

TEST(SeismicTimePowerGainTilingTest, RejectsZeroVectorCores)
{
    EXPECT_THROW(MakeTiling(1, 17, 1, 1, 1, 0, kUb), std::runtime_error);
}

TEST(SeismicTimePowerGainTilingTest, IdentityAndConstantTime)
{
    EXPECT_EQ(MakeTiling(2, 17, 2, 1, 0, 4, kUb).identity, 1U);
    EXPECT_EQ(MakeTiling(2, 17, 1, 0, -2, 4, kUb).identity, 1U);
}

TEST(SeismicTimePowerGainTilingTest, SelectPowerMode)
{
    const auto t = MakeTiling(3, kTileElements + 1, 2, 0.5, 2, 4, kUb);
    EXPECT_EQ(t.integer_power_mode, kSquarePower);
    EXPECT_EQ(t.total_tiles, 6U);
    EXPECT_EQ(t.blocks, 4U);
    EXPECT_EQ(MakeTiling(1, 7, 1, 1, -1, 1, kUb).integer_power_mode, kGeneralPower);
}

TEST(SeismicTimePowerGainTilingTest, InvalidTimes)
{
    EXPECT_THROW(MakeTiling(1, 5, 0, 1, 2, 1, kUb), std::invalid_argument);
    EXPECT_THROW(MakeTiling(1, 5, 1, -1, 2, 1, kUb), std::invalid_argument);
    EXPECT_THROW(MakeTiling(1, 5, 2, 0, 100, 1, kUb), std::invalid_argument);
}
} // namespace
