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
 * Conv3DGeluGrad 切分算法核心（不依赖 platform_ascendc / gert）。
 * 抽出后 ophost UT 可以直接覆盖 totalNum / blockFactor / ubFactor。
 */

#ifndef CONV3D_GELU_GRAD_TILING_CORE_H
#define CONV3D_GELU_GRAD_TILING_CORE_H

#include <cstdint>

#include "../op_kernel/conv3d_gelu_grad_tiling.h"

namespace Conv3DGeluGradHost {

constexpr int64_t kUbFactor = 1024;
constexpr int64_t kAlignFloats = 8;

struct Conv3DGeluGradPlan {
    Conv3DGeluGradTilingData tiling{};
    uint32_t blockDim = 0;
};

inline bool ComputeConv3DGeluGradTilingCore(int64_t totalNum, int64_t aivNum, Conv3DGeluGradPlan& plan)
{
    if (totalNum < 0) {
        return false;
    }
    if (aivNum <= 0) {
        aivNum = 1;
    }
    int64_t blockFactor = (totalNum + aivNum - 1) / aivNum;
    blockFactor = (blockFactor + kAlignFloats - 1) / kAlignFloats * kAlignFloats;
    plan.tiling.totalNum = totalNum;
    plan.tiling.blockFactor = blockFactor;
    plan.tiling.ubFactor = kUbFactor;
    plan.blockDim = static_cast<uint32_t>(aivNum);
    return true;
}

} // namespace Conv3DGeluGradHost

#endif // CONV3D_GELU_GRAD_TILING_CORE_H
