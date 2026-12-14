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
 * See the License for the specific language.
 */

#ifndef COMPLEX64_MUL_GRAD_TILING_CORE_H
#define COMPLEX64_MUL_GRAD_TILING_CORE_H

#include <cstdint>

#include "og_elementwise_tiling.h"

#include "../op_kernel/complex64_mul_grad_tiling.h"

namespace Complex64MulGradHost {

constexpr int64_t QUEUE_SLOTS = 9; // 2*(3+1)+1
constexpr int64_t NCHW_SLOTS = 3;
constexpr int64_t COL_PING_SLOTS = 1; // 合回只需一个整 tile 列布局槽
constexpr int64_t FLOATS_PER_COMPLEX = 2;
constexpr int64_t UB_SLOT_FACTOR = (QUEUE_SLOTS + NCHW_SLOTS + COL_PING_SLOTS) * FLOATS_PER_COMPLEX;
constexpr int64_t TRANS_TMP_BYTES = 0;
constexpr int64_t ALIGN_FLOATS = 64;
constexpr int64_t UB_BUDGET_BYTES = OgOpsCommon::UB_KERNEL_BUDGET_BYTES;
constexpr int64_t TILE_FLOATS_CAP = ((UB_BUDGET_BYTES - TRANS_TMP_BYTES) /
                                     (UB_SLOT_FACTOR * static_cast<int64_t>(sizeof(float)))) /
                                    ALIGN_FLOATS * ALIGN_FLOATS;

struct Complex64MulGradPlan {
    uint64_t tilingKey = COMPLEX64_MUL_GRAD_TILING_KEY;
    uint32_t blockDim = 0;
    uint64_t totalWorkspace = 0;
};

constexpr int64_t kMinComplexPerCore = 8192;

inline void LimitBlocksForLaunch(int64_t totalElems, Complex64MulGradTilingData& tiling, Complex64MulGradPlan& plan)
{
    if (totalElems <= 0 || plan.blockDim <= 1) {
        return;
    }
    uint32_t need = static_cast<uint32_t>((totalElems + kMinComplexPerCore - 1) / kMinComplexPerCore);
    if (need < 1) {
        need = 1;
    }
    if (need < plan.blockDim) {
        plan.blockDim = need;
        tiling.coreNum = static_cast<int64_t>(need);
    }
}

inline bool ComputeComplex64MulGradTilingCore(int64_t totalElems, uint32_t aivNum, uint64_t libApiWorkspace,
                                              Complex64MulGradTilingData& tiling, Complex64MulGradPlan& plan)
{
    if (!OgOpsCommon::ComputeElementwiseTilingCore(totalElems, aivNum, libApiWorkspace, TILE_FLOATS_CAP,
                                                   COMPLEX64_MUL_GRAD_TILING_KEY, tiling, plan, ALIGN_FLOATS)) {
        return false;
    }
    LimitBlocksForLaunch(totalElems, tiling, plan);
    return true;
}

} // namespace Complex64MulGradHost

#endif
