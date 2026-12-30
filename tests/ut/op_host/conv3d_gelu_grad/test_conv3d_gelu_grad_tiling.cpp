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
 * Conv3DGeluGrad ophost UT：切分算法核心（conv3d_gelu_grad_tiling_core.h）。
 */

#include <gtest/gtest.h>

#include "conv3d_gelu_grad_tiling_core.h"

TEST(Conv3DGeluGradTiling, AlignsBlockFactorToEight)
{
    Conv3DGeluGradHost::Conv3DGeluGradPlan plan;
    ASSERT_TRUE(Conv3DGeluGradHost::ComputeConv3DGeluGradTilingCore(100, 8, plan));
    EXPECT_EQ(plan.tiling.totalNum, 100);
    EXPECT_EQ(plan.tiling.blockFactor, 16); // ceil(100/8)=13 -> 16
    EXPECT_EQ(plan.tiling.ubFactor, 1024);
    EXPECT_EQ(plan.blockDim, 8u);
}

TEST(Conv3DGeluGradTiling, ZeroAivFallsBackToOneCore)
{
    Conv3DGeluGradHost::Conv3DGeluGradPlan plan;
    ASSERT_TRUE(Conv3DGeluGradHost::ComputeConv3DGeluGradTilingCore(32, 0, plan));
    EXPECT_EQ(plan.blockDim, 1u);
    EXPECT_EQ(plan.tiling.blockFactor, 32);
}

TEST(Conv3DGeluGradTiling, EmptyInputYieldsEmptyPlan)
{
    Conv3DGeluGradHost::Conv3DGeluGradPlan plan;
    ASSERT_TRUE(Conv3DGeluGradHost::ComputeConv3DGeluGradTilingCore(0, 8, plan));
    EXPECT_EQ(plan.tiling.totalNum, 0);
    EXPECT_EQ(plan.tiling.blockFactor, 0);
}

TEST(Conv3DGeluGradTiling, RejectsNegativeTotal)
{
    Conv3DGeluGradHost::Conv3DGeluGradPlan plan;
    EXPECT_FALSE(Conv3DGeluGradHost::ComputeConv3DGeluGradTilingCore(-1, 8, plan));
}
