// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 (the "License").

#include <gtest/gtest.h>
#include <cstdint>
#include <stdexcept>
#include "trace_agc_rms_tiling_core.h"

namespace {
using namespace TraceAgcRmsHost;
constexpr uint64_t kUb = 192U * 1024U;

TEST(TraceAgcRmsTilingTest, RejectsZeroVectorCores)
{
    TraceAgcRmsTilingData t{};
    EXPECT_FALSE(MakePlan(1, 7, 3, 1e-5F, 0, kUb, t));
}

TEST(TraceAgcRmsTilingTest, Halo)
{
    TraceAgcRmsTilingData t{};
    ASSERT_TRUE(MakePlan(2, 1025, 31, 1e-5F, 8, kUb, t));
    EXPECT_EQ(t.radius, 15);
    EXPECT_EQ(t.useStreaming, 0);
    EXPECT_EQ(t.tasksPerRow, 2);
    EXPECT_EQ(t.blockDim, 4);
}

TEST(TraceAgcRmsTilingTest, StreamingWindow)
{
    TraceAgcRmsTilingData t{};
    ASSERT_TRUE(MakePlan(3, 7, kMaxWindow, 1e-5F, 2, kUb, t));
    EXPECT_EQ(t.useStreaming, 1);
    EXPECT_EQ(t.tileLen % kTileAlign, 0);
    EXPECT_EQ(t.blockDim, 2);
}

TEST(TraceAgcRmsTilingTest, PaddedPlanesFitExactly)
{
    TraceAgcRmsTilingData t{};
    constexpr auto required = (14 * kTileAlign + 5 * kAlignmentPad) * kTypeSize;
    EXPECT_FALSE(MakePlan(1, 8192, kMaxWindow, 1e-6F, 8, required - 1, t));
    ASSERT_TRUE(MakePlan(1, 8192, kMaxWindow, 1e-6F, 8, required, t));
    EXPECT_EQ(t.tileLen, kTileAlign);
    EXPECT_EQ(t.windowChunk, t.tileLen);
    ASSERT_TRUE(MakePlan(1, 8192, 17, 1e-6F, 8, kUb, t));
    EXPECT_EQ(t.useStreaming, 0);
    EXPECT_GE(t.extCap, t.tileLen + 16 + kAlignmentPad);
}

TEST(TraceAgcRmsTilingTest, InvalidWindowAndResources)
{
    TraceAgcRmsTilingData t{};
    EXPECT_FALSE(MakePlan(1, 7, 2, 1e-5F, 2, kUb, t));
    EXPECT_FALSE(MakePlan(1, 7, 1, 0, 2, kUb, t));
    EXPECT_FALSE(MakePlan(1, 7, 1, 1e-5F, 2, 0, t));
}
} // namespace
