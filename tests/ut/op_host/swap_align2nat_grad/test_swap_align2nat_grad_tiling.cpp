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
 * SwapAlign2NatGrad ophost UT：整行分核、64B 对齐、行覆盖性、UB 预算与大 W 兜底。
 */

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "og_index_tiling.h"
#include "swap_align2nat_grad_tiling_core.h"

namespace {

using SwapAlign2NatGradHost::ComputeSwapAlign2NatGradTilingCore;
using SwapAlign2NatGradHost::SWAP_ALIGN2NAT_GRAD_MIN_OUT_ROWS;
using SwapAlign2NatGradHost::SWAP_ALIGN2NAT_GRAD_UB_BUDGET_BYTES;

constexpr uint32_t kAivNum = 40; // 910B3

struct GradShape {
    int64_t n;
    int64_t c;
    int64_t h;
    int64_t w;
    int64_t lambdaVal;
};

const std::vector<GradShape>& RepresentativeShapes()
{
    static const std::vector<GradShape> kShapes = {
        {2, 4, 10, 10, 2}, {1, 16, 100, 100, 2}, {1, 64, 50, 50, 4}, {1, 4, 33, 33, 2},    {1, 16, 7, 9, 1},
        {1, 16, 1, 1, 1},  {0, 4, 10, 10, 2},    {1, 4, 0, 10, 2},   {1, 16, 128, 128, 2}, {1, 16, 200, 200, 2},
    };
    return kShapes;
}

void ExpectAlignedRowCoverage(const SwapAlign2NatGradTilingData& tiling)
{
    if (tiling.totalRows == 0) {
        EXPECT_EQ(tiling.rowsPerCore, 0);
        EXPECT_EQ(tiling.blockDim, 1);
        return;
    }
    EXPECT_GT(tiling.rowsPerCore, 0);
    EXPECT_GE(tiling.blockDim, 1);
    EXPECT_LE(tiling.blockDim, static_cast<int64_t>(kAivNum));
    const int64_t period = OgOpsCommon::IndexRowPeriod(tiling.w);
    EXPECT_EQ(tiling.rowsPerCore % period, 0);
    EXPECT_EQ((tiling.rowsPerCore * tiling.w) % OgOpsCommon::INDEX_ALIGN_FLOATS, 0);

    int64_t cursor = 0;
    for (int64_t core = 0; core < tiling.blockDim; ++core) {
        const int64_t start = core * tiling.rowsPerCore;
        int64_t end = start + tiling.rowsPerCore;
        if (end > tiling.totalRows) {
            end = tiling.totalRows;
        }
        EXPECT_EQ(start, cursor);
        EXPECT_GT(end, start);
        EXPECT_EQ((start * tiling.w) % OgOpsCommon::INDEX_ALIGN_FLOATS, 0);
        cursor = end;
    }
    EXPECT_EQ(cursor, tiling.totalRows);
}

void ExpectFastBufferBudget(const SwapAlign2NatGradTilingData& tiling)
{
    const int64_t budget = SWAP_ALIGN2NAT_GRAD_UB_BUDGET_BYTES / static_cast<int64_t>(sizeof(float));
    const int64_t wPad = OgOpsCommon::IndexAlignUp(tiling.w);
    const int64_t used = tiling.rowsPerBand * wPad + tiling.bandOutRows * tiling.wout + 5 * tiling.w;
    EXPECT_LE(used, budget);
    EXPECT_GE(tiling.rowsPerBand, 1);
    EXPECT_LE(tiling.rowsPerBand, tiling.h);
    EXPECT_GE(tiling.bandOutRows, SWAP_ALIGN2NAT_GRAD_MIN_OUT_ROWS);
}

} // namespace

TEST(SwapAlign2NatGradTiling, PlanFilledForRepresentativeShapes)
{
    for (const GradShape& s : RepresentativeShapes()) {
        SwapAlign2NatGradTilingData tiling{};
        SwapAlign2NatGradHost::SwapAlign2NatGradPlan plan;
        ASSERT_TRUE(ComputeSwapAlign2NatGradTilingCore(s.n, s.c, s.h, s.w, s.lambdaVal, kAivNum, tiling, plan))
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
        EXPECT_EQ(tiling.totalIn, s.n * s.c * s.h * s.w);
        EXPECT_EQ(tiling.totalRows, tiling.w > 0 ? tiling.totalIn / tiling.w : 0);
        EXPECT_EQ(plan.blockDim, static_cast<uint32_t>(tiling.blockDim));
        EXPECT_EQ(plan.totalWorkspace, 0U);
        ExpectAlignedRowCoverage(tiling);
        if (plan.tilingKey == SWAP_ALIGN2NAT_GRAD_TILING_KEY_FAST && tiling.totalRows > 0) {
            ExpectFastBufferBudget(tiling);
        } else if (plan.tilingKey == SWAP_ALIGN2NAT_GRAD_TILING_KEY_SCALAR) {
            EXPECT_EQ(tiling.rowsPerBand, 0);
            EXPECT_EQ(tiling.bandOutRows, 0);
        }
    }
}

TEST(SwapAlign2NatGradTiling, LargeShapesKeepFastPath)
{
    for (const GradShape& s :
         {GradShape{1, 16, 128, 128, 2}, GradShape{1, 16, 200, 200, 2}, GradShape{1, 64, 50, 50, 4}}) {
        SwapAlign2NatGradTilingData tiling{};
        SwapAlign2NatGradHost::SwapAlign2NatGradPlan plan;
        ASSERT_TRUE(ComputeSwapAlign2NatGradTilingCore(s.n, s.c, s.h, s.w, s.lambdaVal, kAivNum, tiling, plan));
        EXPECT_EQ(plan.tilingKey, SWAP_ALIGN2NAT_GRAD_TILING_KEY_FAST);
        ExpectFastBufferBudget(tiling);
    }
}

TEST(SwapAlign2NatGradTiling, HugeWidthFallsBackToScalar)
{
    SwapAlign2NatGradTilingData tiling{};
    SwapAlign2NatGradHost::SwapAlign2NatGradPlan plan;
    // λ=1, W=40000：x 索引/权重本身已超过 128KB 预算，必须走标量兜底。
    ASSERT_TRUE(ComputeSwapAlign2NatGradTilingCore(1, 1, 1, 40000, 1, kAivNum, tiling, plan));
    EXPECT_EQ(plan.tilingKey, SWAP_ALIGN2NAT_GRAD_TILING_KEY_SCALAR);
    EXPECT_EQ(tiling.rowsPerBand, 0);
    EXPECT_EQ(tiling.bandOutRows, 0);
    ExpectAlignedRowCoverage(tiling);
}

TEST(SwapAlign2NatGradTiling, EmptyInputYieldsEmptyPlan)
{
    SwapAlign2NatGradTilingData tiling{};
    SwapAlign2NatGradHost::SwapAlign2NatGradPlan plan;

    ASSERT_TRUE(ComputeSwapAlign2NatGradTilingCore(0, 4, 10, 10, 2, kAivNum, tiling, plan));
    EXPECT_EQ(tiling.totalIn, 0);
    EXPECT_EQ(tiling.totalRows, 0);
    EXPECT_EQ(tiling.blockDim, 1);

    ASSERT_TRUE(ComputeSwapAlign2NatGradTilingCore(1, 4, 0, 10, 2, kAivNum, tiling, plan));
    EXPECT_EQ(tiling.totalIn, 0);
    EXPECT_EQ(tiling.blockDim, 1);
}

TEST(SwapAlign2NatGradTiling, ZeroAivFallsBackToOneCore)
{
    SwapAlign2NatGradTilingData tiling{};
    SwapAlign2NatGradHost::SwapAlign2NatGradPlan plan;
    ASSERT_TRUE(ComputeSwapAlign2NatGradTilingCore(1, 16, 100, 100, 2, 0U, tiling, plan));
    EXPECT_EQ(tiling.blockDim, 1);
    EXPECT_EQ(plan.blockDim, 1U);
}

TEST(SwapAlign2NatGradTiling, RejectsInvalidShapesAndAttrs)
{
    SwapAlign2NatGradTilingData tiling{};
    SwapAlign2NatGradHost::SwapAlign2NatGradPlan plan;

    EXPECT_FALSE(ComputeSwapAlign2NatGradTilingCore(-1, 4, 10, 10, 2, kAivNum, tiling, plan));
    EXPECT_FALSE(ComputeSwapAlign2NatGradTilingCore(1, 0, 10, 10, 2, kAivNum, tiling, plan));
    EXPECT_FALSE(ComputeSwapAlign2NatGradTilingCore(1, 6, 10, 10, 2, kAivNum, tiling, plan));
    EXPECT_FALSE(ComputeSwapAlign2NatGradTilingCore(1, 4, -1, 10, 2, kAivNum, tiling, plan));
    EXPECT_FALSE(ComputeSwapAlign2NatGradTilingCore(1, 4, 10, -1, 2, kAivNum, tiling, plan));
    EXPECT_FALSE(ComputeSwapAlign2NatGradTilingCore(1, 4, 10, 10, 0, kAivNum, tiling, plan));
    EXPECT_FALSE(ComputeSwapAlign2NatGradTilingCore(1, 4, 10, 10, -2, kAivNum, tiling, plan));
}
