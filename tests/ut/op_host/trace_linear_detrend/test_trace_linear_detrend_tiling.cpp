// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 (the "License").

#include <gtest/gtest.h>
#include <cstdint>
#include <stdexcept>
#include "trace_linear_detrend_tiling_core.h"

namespace {
using namespace trace_linear_detrend_impl;
constexpr uint64_t kUb = 192U * 1024U;

TEST(TraceLinearDetrendTilingTest, ShortTraces)
{
    EXPECT_FLOAT_EQ(MakeTiling(1, 1, 8, kUb).inverse_centered_square_sum, 0.0F);
    EXPECT_FLOAT_EQ(MakeTiling(1, 2, 8, kUb).center, 0.5F);
}

TEST(TraceLinearDetrendTilingTest, CenteredCoordinates)
{
    const auto t = MakeTiling(7, 5, 4, kUb);
    EXPECT_EQ(t.blocks, 4U);
    EXPECT_FLOAT_EQ(t.center, 2.0F);
    EXPECT_FLOAT_EQ(t.inverse_centered_square_sum, 0.1F);
}

TEST(TraceLinearDetrendTilingTest, InvalidSizeAndResources)
{
    EXPECT_THROW(MakeTiling(1, (1U << 24) + 1, 1, kUb), std::invalid_argument);
    EXPECT_THROW(MakeTiling(1, 7, 0, kUb), std::runtime_error);
    EXPECT_THROW(MakeTiling(1, 7, 1, 0), std::runtime_error);
}
} // namespace
