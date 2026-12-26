// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 (the "License").

#include <gtest/gtest.h>
#include <cstdint>
#include <stdexcept>
#include "trace_zero_crossing_rate_tiling_core.h"

namespace {
using namespace trace_zero_crossing_rate_impl;
constexpr uint64_t kUb = 192U * 1024U;

TEST(TraceZeroCrossingRateTilingTest, RejectsZeroVectorCores)
{
    EXPECT_THROW(MakeTiling(1, 3, 0, kUb), std::runtime_error);
}

TEST(TraceZeroCrossingRateTilingTest, Singleton)
{
    const auto t = MakeTiling(1, 1, 8, kUb);
    EXPECT_EQ(t.blocks, 1U);
    EXPECT_EQ(t.cols, 1U);
}

TEST(TraceZeroCrossingRateTilingTest, RowOwnership)
{
    const auto t = MakeTiling(17, 1025, 8, kUb);
    EXPECT_EQ(t.blocks, 8U);
    EXPECT_EQ(t.rows, 17U);
    EXPECT_EQ(t.cols, 1025U);
    EXPECT_EQ(MakeTiling(3, 2, 8, kUb).blocks, 3U);
}

TEST(TraceZeroCrossingRateTilingTest, CountAndResourceLimits)
{
    EXPECT_THROW(MakeTiling(1, 0, 1, kUb), std::invalid_argument);
    EXPECT_THROW(MakeTiling(1, uint64_t{INT32_MAX} + 2, 1, kUb), std::runtime_error);
    EXPECT_THROW(MakeTiling(1, 2, 1, 0), std::runtime_error);
}
} // namespace
