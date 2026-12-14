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
 * Complex64Mul ophost UT：按 complex64 个数切分；连续搬每复数 2 个 float。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "complex64_mul_tiling_core.h"

namespace {

constexpr uint32_t kAivNum = 40;
constexpr uint64_t kLibApiWorkspace = 16 * 1024 * 1024;

const std::vector<int64_t>& TotalElemsCases()
{
    static const std::vector<int64_t> kCases = {0, 1, 7, 8, 9, 64, 1000, 2048, 3072, 4096, 65537, 19660800};
    return kCases;
}

} // namespace

TEST(Complex64MulTiling, TileFloatsFitsUbBudget)
{
    EXPECT_EQ(Complex64MulHost::UB_SLOT_FACTOR, 18);
    EXPECT_EQ(Complex64MulHost::UB_BUDGET_BYTES, 160 * 1024);
    EXPECT_EQ(Complex64MulHost::TRANS_TMP_BYTES, 0);
    EXPECT_EQ(Complex64MulHost::ALIGN_FLOATS, 64);
    EXPECT_LE(
        Complex64MulHost::TILE_FLOATS_CAP * static_cast<int64_t>(sizeof(float)) * Complex64MulHost::UB_SLOT_FACTOR +
            Complex64MulHost::TRANS_TMP_BYTES,
        Complex64MulHost::UB_BUDGET_BYTES);
    EXPECT_GT(Complex64MulHost::TILE_FLOATS_CAP, 0);
    EXPECT_EQ(Complex64MulHost::TILE_FLOATS_CAP % Complex64MulHost::ALIGN_FLOATS, 0);
}

TEST(Complex64MulTiling, PlanIsFilledForRepresentativeShapes)
{
    for (int64_t total : TotalElemsCases()) {
        Complex64MulTilingData tiling{};
        Complex64MulHost::Complex64MulPlan plan;
        ASSERT_TRUE(Complex64MulHost::ComputeComplex64MulTilingCore(total, kAivNum, kLibApiWorkspace, tiling, plan))
            << "total=" << total;
        EXPECT_EQ(tiling.totalElems, total);
        uint32_t expectCores = kAivNum;
        if (total > 0) {
            uint32_t need = static_cast<uint32_t>((total + Complex64MulHost::kMinComplexPerCore - 1) /
                                                  Complex64MulHost::kMinComplexPerCore);
            if (need < expectCores) {
                expectCores = need == 0 ? 1 : need;
            }
        }
        EXPECT_EQ(tiling.coreNum, static_cast<int64_t>(expectCores));
        EXPECT_EQ(plan.blockDim, expectCores);
        EXPECT_EQ(plan.tilingKey, COMPLEX64_MUL_TILING_KEY);
        EXPECT_GT(tiling.tileFloats, 0);
        EXPECT_EQ(tiling.tileFloats % Complex64MulHost::ALIGN_FLOATS, 0);
        EXPECT_LE(tiling.tileFloats, Complex64MulHost::TILE_FLOATS_CAP);
    }
}

TEST(Complex64MulTiling, SimdAlignIsOneVectorTick)
{
    EXPECT_EQ(Complex64MulHost::ALIGN_FLOATS, 64);
    EXPECT_EQ(Complex64MulHost::TILE_FLOATS_CAP % 64, 0);
    EXPECT_GE(Complex64MulHost::TILE_FLOATS_CAP, 64);
}

TEST(Complex64MulTiling, DegenerateInputs)
{
    Complex64MulTilingData tiling{};
    Complex64MulHost::Complex64MulPlan plan;
    EXPECT_FALSE(Complex64MulHost::ComputeComplex64MulTilingCore(-1, kAivNum, 0, tiling, plan));
    ASSERT_TRUE(Complex64MulHost::ComputeComplex64MulTilingCore(1024, 0, 0, tiling, plan));
    EXPECT_EQ(plan.blockDim, 1u);
    EXPECT_EQ(tiling.coreNum, 1);
}
