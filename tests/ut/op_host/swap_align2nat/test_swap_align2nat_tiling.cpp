/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * SwapAlign2Nat 前向 ophost UT：整行分核、64B 对齐、行覆盖性、UB 预算与大 W 兜底。
 */

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "og_index_tiling.h"
#include "swap_align2nat_tiling_core.h"

namespace {

using SwapAlign2NatHost::ComputeSwapAlign2NatTilingCore;
using SwapAlign2NatHost::IsPerfectSquare;
using SwapAlign2NatHost::SWAP_ALIGN2NAT_FIXED_FLOATS_PER_ROW;
using SwapAlign2NatHost::SWAP_ALIGN2NAT_UB_BUDGET_BYTES;

constexpr uint32_t kAivNum = 40; // 910B3

struct SwapShape {
    int64_t n;
    int64_t c;
    int64_t h;
    int64_t w;
    int64_t lambdaVal;
    float padVal;
};

const std::vector<SwapShape>& RepresentativeShapes()
{
    static const std::vector<SwapShape> kShapes = {
        {2, 4, 10, 10, 2, -6.0F}, {1, 16, 100, 100, 2, -6.0F}, {1, 64, 50, 50, 4, -6.0F},   {1, 4, 33, 33, 2, 0.0F},
        {1, 16, 7, 9, 1, -6.0F},  {1, 16, 128, 128, 2, -6.0F}, {1, 16, 200, 200, 2, -6.0F}, {1, 16, 1, 1, 1, -6.0F},
        {0, 4, 10, 10, 2, -6.0F}, {1, 4, 0, 10, 2, -6.0F},
    };
    return kShapes;
}

int64_t RowPeriod(int64_t rowLen) { return OgOpsCommon::IndexRowPeriod(rowLen); }

void ExpectAlignedRowCoverage(const SwapAlign2NatTilingData& tiling)
{
    if (tiling.totalRows == 0) {
        EXPECT_EQ(tiling.rowsPerCore, 0);
        EXPECT_EQ(tiling.blockDim, 1);
        return;
    }
    EXPECT_GT(tiling.rowsPerCore, 0);
    EXPECT_GE(tiling.blockDim, 1);
    EXPECT_LE(tiling.blockDim, static_cast<int64_t>(kAivNum));
    const int64_t period = RowPeriod(tiling.wout);
    EXPECT_EQ(tiling.rowsPerCore % period, 0);
    EXPECT_EQ((tiling.rowsPerCore * tiling.wout) % OgOpsCommon::INDEX_ALIGN_FLOATS, 0);

    int64_t cursor = 0;
    for (int64_t core = 0; core < tiling.blockDim; ++core) {
        const int64_t start = core * tiling.rowsPerCore;
        int64_t end = start + tiling.rowsPerCore;
        if (end > tiling.totalRows) {
            end = tiling.totalRows;
        }
        EXPECT_EQ(start, cursor);
        EXPECT_GT(end, start);
        EXPECT_EQ((start * tiling.wout) % OgOpsCommon::INDEX_ALIGN_FLOATS, 0);
        cursor = end;
    }
    EXPECT_EQ(cursor, tiling.totalRows);
}

void ExpectFastBufferBudget(const SwapAlign2NatTilingData& tiling)
{
    const int64_t budget = SWAP_ALIGN2NAT_UB_BUDGET_BYTES / static_cast<int64_t>(sizeof(float));
    const int64_t bandRows = tiling.chunkSrcRows > 0 ? tiling.chunkSrcRows : 1;
    const int64_t used = 2 * bandRows * tiling.w + 3 * tiling.w + SWAP_ALIGN2NAT_FIXED_FLOATS_PER_ROW * tiling.wout;
    EXPECT_LE(used, budget);
    EXPECT_GE(tiling.rowsPerChunk, 1);
    if (tiling.chunkSrcRows >= 2) {
        EXPECT_LE(tiling.lambdaVal * (tiling.rowsPerChunk - 1) + 2, tiling.chunkSrcRows);
    }
}

} // namespace

TEST(SwapAlign2NatTiling, AlignedRowPlanProperties)
{
    for (int64_t totalRows : {0, 1, 7, 13, 160, 4096, 13312}) {
        for (int64_t rowLen : {5, 13, 17, 25, 50, 64, 100, 128, 200}) {
            OgOpsCommon::AlignedRowPlan plan;
            ASSERT_TRUE(OgOpsCommon::ComputeAlignedRowPlan(totalRows, rowLen, kAivNum, plan));
            EXPECT_EQ(plan.totalRows, totalRows);
            if (totalRows == 0) {
                EXPECT_EQ(plan.rowsPerCore, 0);
                EXPECT_EQ(plan.blockDim, 1U);
                continue;
            }
            EXPECT_GT(plan.rowsPerCore, 0);
            EXPECT_GE(plan.blockDim, 1U);
            EXPECT_LE(plan.blockDim, kAivNum);
            EXPECT_EQ(plan.rowsPerCore % RowPeriod(rowLen), 0);
            EXPECT_EQ((plan.rowsPerCore * rowLen) % OgOpsCommon::INDEX_ALIGN_FLOATS, 0);

            int64_t cursor = 0;
            for (uint32_t core = 0; core < plan.blockDim; ++core) {
                const int64_t start = static_cast<int64_t>(core) * plan.rowsPerCore;
                int64_t end = start + plan.rowsPerCore;
                if (end > totalRows) {
                    end = totalRows;
                }
                EXPECT_EQ(start, cursor);
                EXPECT_GT(end, start);
                EXPECT_EQ((start * rowLen) % OgOpsCommon::INDEX_ALIGN_FLOATS, 0);
                cursor = end;
            }
            EXPECT_EQ(cursor, totalRows);
        }
    }
}

TEST(SwapAlign2NatTiling, PerfectSquareCheck)
{
    for (int64_t c : {1, 4, 9, 16, 64, 100, 1024}) {
        int64_t root = 0;
        EXPECT_TRUE(IsPerfectSquare(c, root)) << "c=" << c;
        EXPECT_EQ(root * root, c);
    }
    for (int64_t c : {0, 2, 6, 15, 17, 63, 101}) {
        int64_t root = 0;
        EXPECT_FALSE(IsPerfectSquare(c, root)) << "c=" << c;
    }
    int64_t root = 0;
    EXPECT_FALSE(IsPerfectSquare(-4, root));
}

TEST(SwapAlign2NatTiling, PlanFilledForRepresentativeShapes)
{
    for (const SwapShape& s : RepresentativeShapes()) {
        SwapAlign2NatTilingData tiling{};
        SwapAlign2NatHost::SwapAlign2NatPlan plan;
        ASSERT_TRUE(ComputeSwapAlign2NatTilingCore(s.n, s.c, s.h, s.w, s.lambdaVal, s.padVal, kAivNum, tiling, plan))
            << "shape=" << s.n << "," << s.c << "," << s.h << "," << s.w << " lambda=" << s.lambdaVal;

        const int64_t v = static_cast<int64_t>(std::lround(std::sqrt(static_cast<double>(s.c))));
        EXPECT_EQ(tiling.n, s.n);
        EXPECT_EQ(tiling.c, s.c);
        EXPECT_EQ(tiling.h, s.h);
        EXPECT_EQ(tiling.w, s.w);
        EXPECT_EQ(tiling.vin, v);
        EXPECT_EQ(tiling.uin, v);
        EXPECT_EQ(tiling.vout, s.lambdaVal * v);
        EXPECT_EQ(tiling.uout, s.lambdaVal * v);
        EXPECT_EQ(tiling.hout, (s.h + s.lambdaVal - 1) / s.lambdaVal);
        EXPECT_EQ(tiling.wout, (s.w + s.lambdaVal - 1) / s.lambdaVal);
        EXPECT_EQ(tiling.lambdaVal, s.lambdaVal);
        EXPECT_EQ(tiling.totalOut, s.n * tiling.vout * tiling.uout * tiling.hout * tiling.wout);
        EXPECT_EQ(tiling.totalRows, tiling.wout > 0 ? tiling.totalOut / tiling.wout : 0);
        EXPECT_FLOAT_EQ(tiling.padVal, s.padVal);
        EXPECT_EQ(plan.blockDim, static_cast<uint32_t>(tiling.blockDim));
        EXPECT_EQ(plan.totalWorkspace, 0U);
        ExpectAlignedRowCoverage(tiling);
        if (plan.tilingKey == SWAP_ALIGN2NAT_TILING_KEY_FAST && tiling.totalRows > 0) {
            ExpectFastBufferBudget(tiling);
        } else if (plan.tilingKey == SWAP_ALIGN2NAT_TILING_KEY_SCALAR) {
            EXPECT_EQ(tiling.rowsPerChunk, 0);
            EXPECT_EQ(tiling.chunkSrcRows, 0);
        }
    }
}

TEST(SwapAlign2NatTiling, LargeShapesKeepFastPath)
{
    for (const SwapShape& s : {SwapShape{1, 16, 128, 128, 2, -6.0F}, SwapShape{1, 16, 200, 200, 2, -6.0F},
                               SwapShape{1, 64, 50, 50, 4, -6.0F}}) {
        SwapAlign2NatTilingData tiling{};
        SwapAlign2NatHost::SwapAlign2NatPlan plan;
        ASSERT_TRUE(ComputeSwapAlign2NatTilingCore(s.n, s.c, s.h, s.w, s.lambdaVal, s.padVal, kAivNum, tiling, plan));
        EXPECT_EQ(plan.tilingKey, SWAP_ALIGN2NAT_TILING_KEY_FAST);
        EXPECT_GE(tiling.rowsPerChunk, 1);
        ExpectFastBufferBudget(tiling);
    }
}

TEST(SwapAlign2NatTiling, HugeWidthFallsBackToScalar)
{
    SwapAlign2NatTilingData tiling{};
    SwapAlign2NatHost::SwapAlign2NatPlan plan;
    // λ=1, W=40000：x 索引/权重本身已超过 128KB 预算，必须走标量兜底。
    ASSERT_TRUE(ComputeSwapAlign2NatTilingCore(1, 1, 1, 40000, 1, -6.0F, kAivNum, tiling, plan));
    EXPECT_EQ(plan.tilingKey, SWAP_ALIGN2NAT_TILING_KEY_SCALAR);
    EXPECT_EQ(tiling.rowsPerChunk, 0);
    EXPECT_EQ(tiling.chunkSrcRows, 0);
    ExpectAlignedRowCoverage(tiling);
}

TEST(SwapAlign2NatTiling, CeilOutputSizeWhenNotDivisible)
{
    SwapAlign2NatTilingData tiling{};
    SwapAlign2NatHost::SwapAlign2NatPlan plan;
    ASSERT_TRUE(ComputeSwapAlign2NatTilingCore(1, 4, 33, 33, 2, 0.0F, kAivNum, tiling, plan));
    EXPECT_EQ(tiling.hout, 17);
    EXPECT_EQ(tiling.wout, 17);
    EXPECT_EQ(tiling.totalOut, 4 * 4 * 17 * 17);
}

TEST(SwapAlign2NatTiling, EmptyOutputYieldsEmptyPlan)
{
    SwapAlign2NatTilingData tiling{};
    SwapAlign2NatHost::SwapAlign2NatPlan plan;

    ASSERT_TRUE(ComputeSwapAlign2NatTilingCore(0, 4, 10, 10, 2, -6.0F, kAivNum, tiling, plan));
    EXPECT_EQ(tiling.totalOut, 0);
    EXPECT_EQ(tiling.totalRows, 0);
    EXPECT_EQ(tiling.blockDim, 1);

    ASSERT_TRUE(ComputeSwapAlign2NatTilingCore(1, 4, 0, 10, 2, -6.0F, kAivNum, tiling, plan));
    EXPECT_EQ(tiling.hout, 0);
    EXPECT_EQ(tiling.totalOut, 0);
    EXPECT_EQ(tiling.blockDim, 1);
}

TEST(SwapAlign2NatTiling, ZeroAivFallsBackToOneCore)
{
    SwapAlign2NatTilingData tiling{};
    SwapAlign2NatHost::SwapAlign2NatPlan plan;
    ASSERT_TRUE(ComputeSwapAlign2NatTilingCore(1, 16, 100, 100, 2, -6.0F, 0U, tiling, plan));
    EXPECT_EQ(tiling.blockDim, 1);
    EXPECT_EQ(plan.blockDim, 1U);
}

TEST(SwapAlign2NatTiling, RejectsInvalidShapesAndAttrs)
{
    SwapAlign2NatTilingData tiling{};
    SwapAlign2NatHost::SwapAlign2NatPlan plan;

    EXPECT_FALSE(ComputeSwapAlign2NatTilingCore(-1, 4, 10, 10, 2, -6.0F, kAivNum, tiling, plan));
    EXPECT_FALSE(ComputeSwapAlign2NatTilingCore(1, 0, 10, 10, 2, -6.0F, kAivNum, tiling, plan));
    EXPECT_FALSE(ComputeSwapAlign2NatTilingCore(1, 6, 10, 10, 2, -6.0F, kAivNum, tiling, plan));
    EXPECT_FALSE(ComputeSwapAlign2NatTilingCore(1, 4, -1, 10, 2, -6.0F, kAivNum, tiling, plan));
    EXPECT_FALSE(ComputeSwapAlign2NatTilingCore(1, 4, 10, -1, 2, -6.0F, kAivNum, tiling, plan));
    EXPECT_FALSE(ComputeSwapAlign2NatTilingCore(1, 4, 10, 10, 0, -6.0F, kAivNum, tiling, plan));
    EXPECT_FALSE(ComputeSwapAlign2NatTilingCore(1, 4, 10, 10, -2, -6.0F, kAivNum, tiling, plan));
}
