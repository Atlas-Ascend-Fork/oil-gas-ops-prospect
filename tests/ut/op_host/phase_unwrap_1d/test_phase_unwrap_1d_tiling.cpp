// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 (the "License").

#include <gtest/gtest.h>
#include <cstdint>
#include <stdexcept>
#include "phase_unwrap_1d_tiling_core.h"

namespace {
using namespace PhaseUnwrapHost;
constexpr uint64_t kUb = 192U * 1024U;

TEST(PhaseUnwrap1dTilingTest, IndependentRows)
{
    PhaseUnwrap1dTilingData t{};
    size_t bytes = 0;
    ASSERT_TRUE(MakePlan(9, 33, 4, kUb, 0, t, bytes));
    EXPECT_EQ(t.blocksPerRow, 1);
    EXPECT_EQ(t.rowsPerBlock, 3);
    EXPECT_EQ(t.blockDim, 4);
}

TEST(PhaseUnwrap1dTilingTest, SegmentTailAndWorkspace)
{
    PhaseUnwrap1dTilingData t{};
    size_t bytes = 0;
    const auto n = phase_constants::kMinimumSplitElements + 1;
    ASSERT_TRUE(MakePlan(1, n, 8, kUb, 513, t, bytes));
    ASSERT_EQ(t.blocksPerRow, 8);
    EXPECT_EQ(t.segmentLength, (n + 7) / 8);
    EXPECT_EQ(bytes, 1024U + 8 * (sizeof(int64_t) + phase_constants::kSegmentSyncBytesPerBlock));
}

TEST(PhaseUnwrap1dTilingTest, AdmissionLimits)
{
    PhaseUnwrap1dTilingData t{};
    size_t bytes = 0;
    EXPECT_FALSE(MakePlan(0, 8, 4, kUb, 0, t, bytes));
    EXPECT_FALSE(MakePlan(1, 0, 4, kUb, 0, t, bytes));
    EXPECT_FALSE(MakePlan(1, phase_constants::kContractMaxLength + 1, 4, kUb, 0, t, bytes));
    EXPECT_FALSE(MakePlan(1, 8, 0, kUb, 0, t, bytes));
    EXPECT_FALSE(MakePlan(1, 8, 4, 0, 0, t, bytes));
}
} // namespace
