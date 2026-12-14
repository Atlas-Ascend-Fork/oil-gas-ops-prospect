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

#include <gtest/gtest.h>

#include <cstdint>

#include "complex64_mul_grad_tiling_core.h"
#include "complex64_mul_tiling_core.h"

namespace {

constexpr uint32_t kAivNum = 40;
constexpr uint64_t kLibApiWorkspace = 16 * 1024 * 1024;

} // namespace

TEST(Complex64MulGradTiling, TileFloatsFitsUbBudget)
{
    EXPECT_EQ(Complex64MulGradHost::UB_SLOT_FACTOR, 26);
    EXPECT_EQ(Complex64MulGradHost::UB_BUDGET_BYTES, 160 * 1024);
    EXPECT_EQ(Complex64MulGradHost::TRANS_TMP_BYTES, 0);
    EXPECT_EQ(Complex64MulGradHost::ALIGN_FLOATS, 64);
    EXPECT_LE(Complex64MulGradHost::TILE_FLOATS_CAP * static_cast<int64_t>(sizeof(float)) *
                      Complex64MulGradHost::UB_SLOT_FACTOR +
                  Complex64MulGradHost::TRANS_TMP_BYTES,
              Complex64MulGradHost::UB_BUDGET_BYTES);
    EXPECT_GT(Complex64MulGradHost::UB_SLOT_FACTOR, Complex64MulHost::UB_SLOT_FACTOR);
    EXPECT_LT(Complex64MulGradHost::TILE_FLOATS_CAP, Complex64MulHost::TILE_FLOATS_CAP);
}

TEST(Complex64MulGradTiling, PlanAndDegenerate)
{
    Complex64MulGradTilingData tiling{};
    Complex64MulGradHost::Complex64MulGradPlan plan;
    ASSERT_TRUE(Complex64MulGradHost::ComputeComplex64MulGradTilingCore(2048, kAivNum, kLibApiWorkspace, tiling, plan));
    EXPECT_EQ(tiling.totalElems, 2048);
    EXPECT_EQ(plan.tilingKey, COMPLEX64_MUL_GRAD_TILING_KEY);
    EXPECT_EQ(tiling.tileFloats % Complex64MulGradHost::ALIGN_FLOATS, 0);
    EXPECT_EQ(tiling.tileFloats % 64, 0);

    EXPECT_FALSE(Complex64MulGradHost::ComputeComplex64MulGradTilingCore(-1, kAivNum, 0, tiling, plan));
    ASSERT_TRUE(Complex64MulGradHost::ComputeComplex64MulGradTilingCore(1024, 0, 0, tiling, plan));
    EXPECT_EQ(plan.blockDim, 1u);
}
